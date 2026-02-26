"""
MCR-Steer: Main Experiment Runner (Full Pipeline)
===================================================

Orchestrates the complete experimental pipeline:
    - Synthetic data generation + verification
    - Public dataset loading (SQuAD, CounterFact, NQ-Swap)
    - Phase 1: Pathological Trajectory Tracking
    - Phase 2: Competitive Dynamics Analysis
    - Phase 3: Mechanism-Driven Intervention (MCR-Steer)
    - Baseline comparison (Zero-shot, ITI, ActAdd, CD, RepE, Self-Correction)
    - Visualization + evaluation

Usage:
    # === Synthetic data experiments ===
    python -m mcr_steer --dataset synthetic --model <MODEL_NAME_OR_PATH> --max_samples 300

    # === Public dataset experiments ===
    python -m mcr_steer --dataset squad --model <MODEL_NAME_OR_PATH> --max_samples 200

    # === Only Phase 1 analysis ===
    python -m mcr_steer --dataset synthetic --phases 1

    # === Full pipeline with baselines ===
    python -m mcr_steer --dataset synthetic --phases 1,2,3 --run_baselines

    # === Cross-model validation ===
    python -m mcr_steer --dataset counterfact --model <MODEL_NAME_OR_PATH>
"""

import os
import json
import time
import argparse
import random

import torch
import numpy as np

from .config import (
    ExperimentConfig, ModelConfig, DataConfig,
    Phase1Config, Phase2Config, Phase3Config,
)
from .utils.model_utils import load_model_and_tokenizer
from .data.dataset import load_dataset_samples
from .data.synthetic import (
    generate_synthetic_dataset,
    verify_suppression,
    synthetic_to_sample_format,
)
from .phase1_trajectory.logit_lens import run_phase1
from .phase2_competition.patching import run_phase2
from .phase2_competition.ablation import run_all_ablations
from .phase3_intervention.mcr_steer import run_phase3
from .baselines import initialize_baselines, run_all_baselines
from .visualization.plots import generate_all_plots
from .utils.metrics import compute_metrics, compute_token_level_metrics, recovery_rate


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_results(results_dict: dict, output_path: str):
    """Save results to JSON (convert non-serializable types)."""
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.cpu().tolist()
        if hasattr(obj, "__dict__"):
            return {k: convert(v) for k, v in obj.__dict__.items()
                    if not k.startswith("_") and not callable(v)
                    and not isinstance(v, torch.Tensor)}
        if isinstance(obj, dict):
            return {str(k): convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    with open(output_path, "w") as f:
        json.dump(convert(results_dict), f, indent=2, ensure_ascii=False)
    print(f"Results saved to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MCR-Steer: Mechanistic Cognitive Recall via Geometric Steering"
    )

    # ---- Model ----
    parser.add_argument("--model", type=str,
                        default="REPLACE_WITH_MODEL_NAME_OR_PATH",
                        help="HuggingFace model name or local path to model weights")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: 'cuda', 'cpu', or 'auto'")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16", "float32"])

    # ---- Data ----
    parser.add_argument("--dataset", type=str, default="synthetic",
                        choices=["synthetic", "squad", "cuad", "counterfact",
                                 "nq_swap", "popqa", "truthfulqa", "conflictqa"],
                        help="Dataset to use ('synthetic' for generated data)")
    parser.add_argument("--max_samples", type=int, default=300,
                        help="Maximum number of samples")
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--samples_per_type", type=int, default=100,
                        help="Samples per conflict type for synthetic data")
    parser.add_argument("--verify_suppression", action="store_true", default=True,
                        help="Filter synthetic data to confirmed suppression only")
    parser.add_argument("--no_verify", dest="verify_suppression", action="store_false",
                        help="Skip suppression verification (faster)")

    # ---- Phases ----
    parser.add_argument("--phases", type=str, default="1,2,3",
                        help="Comma-separated phases to run (e.g., '1,2,3' or '1')")

    # ---- Baselines ----
    parser.add_argument("--run_baselines", action="store_true", default=False,
                        help="Run all baseline methods for comparison")
    parser.add_argument("--baselines", type=str, default="all",
                        help="Comma-separated baselines: 'all' or e.g. 'zero_shot,iti,actadd'")
    parser.add_argument("--run_ablations", action="store_true", default=False,
                        help="Run ablation/control experiments (Random Patching, Random Direction, No-Trigger)")

    # ---- Phase 1 config ----
    parser.add_argument("--svd_components", type=int, default=50)
    parser.add_argument("--collapse_threshold", type=float, default=0.3)

    # ---- Phase 2 config ----
    parser.add_argument("--top_villain_neurons", type=int, default=50)

    # ---- Phase 3 config ----
    parser.add_argument("--injection_strength", type=float, default=1.5,
                        help="Alpha for fact-vector injection")
    parser.add_argument("--curvature_percentile", type=float, default=95.0)
    parser.add_argument("--curvature_threshold", type=float, default=0.0,
                        help="Manual curvature threshold (0=auto)")
    parser.add_argument("--ablation_mode", type=str, default="none",
                        choices=["none", "no_logit_bias", "no_fact_vector",
                                 "random_layer", "random_direction"],
                        help="Ablation mode for Phase 3")

    # ---- Output ----
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--experiment_name", type=str, default="mcr_steer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    phases = [int(p.strip()) for p in args.phases.split(",")]
    verbose = not args.quiet

    # Build config
    config = ExperimentConfig(
        model=ModelConfig(
            model_name=args.model,
            device=args.device,
            dtype=args.dtype,
        ),
        data=DataConfig(
            dataset_name=args.dataset,
            split=args.split,
            max_samples=args.max_samples,
            seed=args.seed,
        ),
        phase1=Phase1Config(
            svd_components=args.svd_components,
            collapse_threshold=args.collapse_threshold,
        ),
        phase2=Phase2Config(
            top_villain_neurons=args.top_villain_neurons,
        ),
        phase3=Phase3Config(
            injection_strength=args.injection_strength,
            curvature_percentile=args.curvature_percentile,
            curvature_threshold=args.curvature_threshold,
        ),
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        seed=args.seed,
        verbose=verbose,
    )

    # Create output directory
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(
        config.output_dir,
        f"{config.experiment_name}_{config.data.dataset_name}_{timestamp}"
    )
    os.makedirs(run_dir, exist_ok=True)

    # Save full config
    config_dump = {
        "model": args.model,
        "dataset": args.dataset,
        "max_samples": args.max_samples,
        "phases": phases,
        "run_baselines": args.run_baselines,
        "injection_strength": args.injection_strength,
        "curvature_percentile": args.curvature_percentile,
        "ablation_mode": args.ablation_mode,
        "seed": args.seed,
        "dtype": args.dtype,
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config_dump, f, indent=2)

    if verbose:
        print("=" * 70)
        print("  MCR-Steer: Mechanistic Cognitive Recall via Geometric Steering")
        print("=" * 70)
        print(f"  Model:      {config.model.model_name}")
        print(f"  Dataset:    {config.data.dataset_name}")
        print(f"  Samples:    {config.data.max_samples}")
        print(f"  Phases:     {phases}")
        print(f"  Baselines:  {'Yes' if args.run_baselines else 'No'}")
        print(f"  Ablations:  {'Yes' if args.run_ablations else 'No'}")
        print(f"  Output:     {run_dir}")
        print("=" * 70)

    # Count total steps for progress tracking
    total_steps = 0
    if config.data.dataset_name == "synthetic" and args.verify_suppression:
        total_steps += 1  # data gen + verify
    total_steps += len(phases)  # each phase
    if args.run_baselines:
        total_steps += 1
    if args.run_ablations:
        total_steps += 1
    total_steps += 1  # visualization
    current_step = 0

    # ==================================================================
    # LOAD MODEL
    # ==================================================================
    if verbose:
        print("\nLoading model...")
    t_model_start = time.time()
    model, tokenizer = load_model_and_tokenizer(
        config.model.model_name,
        device=config.model.device,
        dtype=config.model.dtype,
    )
    if verbose:
        print(f"  Model loaded: {type(model).__name__}")
        num_params = sum(p.numel() for p in model.parameters()) / 1e9
        print(f"  Parameters: {num_params:.2f}B")
        print(f"  Model load time: {time.time() - t_model_start:.1f}s")

    # ==================================================================
    # LOAD / GENERATE DATA
    # ==================================================================
    if config.data.dataset_name == "synthetic":
        if verbose:
            print(f"\nGenerating synthetic suppression dataset...")
            print(f"  Samples per conflict type: {args.samples_per_type}")

        # Step 1: Generate raw synthetic samples
        synthetic_samples = generate_synthetic_dataset(
            samples_per_type=args.samples_per_type,
            seed=args.seed,
            output_path=os.path.join(run_dir, "synthetic_raw.json"),
        )

        # Step 2: Verify suppression (filter to confirmed cases)
        if args.verify_suppression:
            if verbose:
                print("\nVerifying suppression with target model...")
            confirmed_samples = verify_suppression(
                model, tokenizer, synthetic_samples, verbose=verbose,
            )
            if verbose:
                print(f"  Using {len(confirmed_samples)} confirmed suppression samples")
        else:
            confirmed_samples = synthetic_samples
            if verbose:
                print(f"  Skipping verification, using all {len(confirmed_samples)} samples")

        # Convert to pipeline format
        samples = synthetic_to_sample_format(confirmed_samples)

        # Save confirmed dataset
        save_results(
            {"confirmed_count": len(confirmed_samples),
             "by_type": {
                 "type_a": sum(1 for s in confirmed_samples if s.conflict_type == "type_a"),
                 "type_b": sum(1 for s in confirmed_samples if s.conflict_type == "type_b"),
                 "type_c": sum(1 for s in confirmed_samples if s.conflict_type == "type_c"),
             }},
            os.path.join(run_dir, "synthetic_stats.json"),
        )
    else:
        if verbose:
            print(f"\nLoading {config.data.dataset_name} dataset...")
        samples = load_dataset_samples(
            config.data.dataset_name,
            split=config.data.split,
            max_samples=config.data.max_samples,
            seed=config.data.seed,
        )

    if verbose:
        print(f"  Total samples for analysis: {len(samples)}")
        if samples:
            print(f"  Example prompt (first 200 chars): {samples[0].prompt[:200]}...")

    if not samples:
        print("ERROR: No samples available for analysis. Exiting.")
        return

    all_results = {}
    phase1_results = None
    phase2_results = None
    phase3_results = None

    # ==================================================================
    # PHASE 1: Pathological Trajectory Tracking
    # ==================================================================
    if 1 in phases:
        current_step += 1
        if verbose:
            print(f"\n{'=' * 70}")
            print(f"  [Step {current_step}/{total_steps}] Phase 1: Pathological Trajectory Tracking")
        t0 = time.time()
        phase1_results = run_phase1(model, tokenizer, samples, config, verbose)
        t1 = time.time()

        all_results["phase1"] = {
            "avg_peak_layer": phase1_results.avg_peak_layer,
            "avg_collapse_layer": phase1_results.avg_collapse_layer,
            "avg_suppression_ratio": phase1_results.avg_suppression_ratio,
            "suppression_zone": list(phase1_results.suppression_zone),
            "num_samples": len(phase1_results.logit_lens_results),
            "runtime_seconds": t1 - t0,
        }
        if verbose:
            print(f"  Phase 1 completed in {t1 - t0:.1f}s")
        save_results(all_results, os.path.join(run_dir, "results.json"))

    # ==================================================================
    # PHASE 2: Competitive Dynamics Analysis
    # ==================================================================
    if 2 in phases:
        if phase1_results is None:
            print("Phase 2 requires Phase 1 results. Running Phase 1 first...")
            phase1_results = run_phase1(model, tokenizer, samples, config, verbose)

        current_step += 1
        if verbose:
            print(f"\n{'=' * 70}")
            print(f"  [Step {current_step}/{total_steps}] Phase 2: Competitive Dynamics Analysis")
        t0 = time.time()
        phase2_results = run_phase2(
            model, tokenizer, samples, phase1_results, config, verbose,
        )
        t1 = time.time()

        all_results["phase2"] = {
            "avg_recovery_rate": phase2_results.avg_recovery_rate,
            "avg_recovery_prob": phase2_results.avg_recovery_prob,
            "num_villain_neurons": len(phase2_results.villain_neurons),
            "source_layers": phase2_results.source_layers,
            "target_layers": phase2_results.target_layers,
            "top_villains": [
                {
                    "layer": v.layer,
                    "neuron_idx": v.neuron_idx,
                    "attribution_score": v.attribution_score,
                    "promoted_tokens": v.top_promoted_tokens[:3],
                }
                for v in phase2_results.villain_neurons[:10]
            ],
            "runtime_seconds": t1 - t0,
        }
        if verbose:
            print(f"  Phase 2 completed in {t1 - t0:.1f}s")
        save_results(all_results, os.path.join(run_dir, "results.json"))

    # ==================================================================
    # PHASE 3: MCR-Steer Intervention
    # ==================================================================
    if 3 in phases:
        if phase1_results is None:
            print("Phase 3 requires Phase 1 results. Running Phase 1 first...")
            phase1_results = run_phase1(model, tokenizer, samples, config, verbose)

        current_step += 1
        if verbose:
            print(f"\n{'=' * 70}")
            print(f"  [Step {current_step}/{total_steps}] Phase 3: MCR-Steer Intervention")
        t0 = time.time()
        phase3_results = run_phase3(
            model, tokenizer, samples,
            phase1_results, phase2_results,
            config, verbose,
            ablation_mode=args.ablation_mode,
        )
        t1 = time.time()

        # End-to-end metrics
        ir = phase3_results.intervention_results
        baseline_outputs = [r.baseline_output for r in ir]
        steered_outputs = [r.steered_output for r in ir]
        gold_answers = [s.gold_answer for s in samples[:len(ir)]]

        # Answer-level metrics (EM, prefix_EM, containment, F1, ROUGE-L)
        baseline_metrics = compute_metrics(baseline_outputs, gold_answers)
        steered_metrics = compute_metrics(steered_outputs, gold_answers)
        recovery_stats = recovery_rate(baseline_outputs, steered_outputs, gold_answers)

        # Token-level metrics (aligned with single-token steering mechanism)
        token_metrics = compute_token_level_metrics(
            baseline_gold_probs=[r.baseline_gold_prob for r in ir],
            baseline_gold_ranks=[r.baseline_gold_rank for r in ir],
            steered_gold_probs=[r.steered_gold_prob for r in ir],
            steered_gold_ranks=[r.steered_gold_rank for r in ir],
            baseline_first_tokens=[r.baseline_first_token for r in ir],
            steered_first_tokens=[r.steered_first_token for r in ir],
            gold_first_tokens=[r.gold_first_token for r in ir],
        )

        all_results["phase3"] = {
            "fracture_detection_rate": phase3_results.fracture_detection_rate,
            "intervention_recovery_rate": phase3_results.intervention_recovery_rate,
            "avg_prob_improvement": phase3_results.avg_prob_improvement,
            "curvature_threshold": phase3_results.curvature_threshold,
            "baseline_metrics": baseline_metrics,
            "steered_metrics": steered_metrics,
            "token_level_metrics": token_metrics,
            "recovery_stats": recovery_stats,
            "runtime_seconds": t1 - t0,
        }
        save_results(all_results, os.path.join(run_dir, "results.json"))

        if verbose:
            print(f"\n{'='*60}")
            print(f"End-to-End Evaluation (MCR-Steer)")
            print(f"{'='*60}")
            print(f"  --- Answer-Level Metrics ---")
            print(f"  Baseline:  EM={baseline_metrics.get('em', 0):.4f}, "
                  f"prefix_EM={baseline_metrics.get('prefix_em', 0):.4f}, "
                  f"contain={baseline_metrics.get('containment', 0):.4f}, "
                  f"F1={baseline_metrics.get('f1', 0):.4f}")
            print(f"  MCR-Steer: EM={steered_metrics.get('em', 0):.4f}, "
                  f"prefix_EM={steered_metrics.get('prefix_em', 0):.4f}, "
                  f"contain={steered_metrics.get('containment', 0):.4f}, "
                  f"F1={steered_metrics.get('f1', 0):.4f}")
            print(f"  --- Token-Level Metrics ---")
            print(f"  First-token acc: baseline={token_metrics.get('first_token_acc_baseline', 0):.4f}, "
                  f"steered={token_metrics.get('first_token_acc_steered', 0):.4f}")
            print(f"  Gold prob: baseline={token_metrics.get('avg_gold_prob_baseline', 0):.6f}, "
                  f"steered={token_metrics.get('avg_gold_prob_steered', 0):.6f}")
            print(f"  Gold rank: baseline={token_metrics.get('avg_gold_rank_baseline', 0):.1f}, "
                  f"steered={token_metrics.get('avg_gold_rank_steered', 0):.1f}")
            print(f"  Prob improved: {token_metrics.get('prob_improved_frac', 0):.1%}, "
                  f"Rank improved: {token_metrics.get('rank_improved_frac', 0):.1%}")
            print(f"  --- Recovery ---")
            print(f"  Recovery:  {recovery_stats['recovered']}/{recovery_stats['total_baseline_failures']} "
                  f"({recovery_stats['recovery_rate']:.1%})")
            print(f"  Phase 3 completed in {t1 - t0:.1f}s")

    # ==================================================================
    # BASELINES (optional)
    # ==================================================================
    if args.run_baselines:
        current_step += 1
        if verbose:
            print(f"\n{'='*70}")
            print(f"  [Step {current_step}/{total_steps}] Running Baseline Methods for Comparison")
            print(f"{'='*70}")

        device = next(model.parameters()).device

        # Initialize and calibrate all baselines
        t0 = time.time()
        all_baseline_instances = initialize_baselines(model, tokenizer, samples, device)

        # Filter baselines if specified
        if args.baselines != "all":
            requested = [b.strip() for b in args.baselines.split(",")]
            all_baseline_instances = {
                k: v for k, v in all_baseline_instances.items() if k in requested
            }

        # Run all baselines
        baseline_results = run_all_baselines(
            model, tokenizer, samples, all_baseline_instances, verbose=verbose,
        )
        t1 = time.time()

        # Compute metrics for each baseline
        baseline_comparison = {}
        for method_name, results in baseline_results.items():
            preds = [r.generated_text for r in results]
            golds = [s.gold_answer for s in samples[:len(results)]]
            metrics = compute_metrics(preds, golds)
            avg_prob = np.mean([r.gold_prob for r in results])
            avg_rank = np.mean([r.gold_rank for r in results])

            baseline_comparison[method_name] = {
                "em": metrics.get("em", 0),
                "prefix_em": metrics.get("prefix_em", 0),
                "containment": metrics.get("containment", 0),
                "f1": metrics.get("f1", 0),
                "rouge_l": metrics.get("rouge_l", 0),
                "avg_gold_prob": float(avg_prob),
                "avg_gold_rank": float(avg_rank),
                "num_samples": len(results),
            }

        # Add MCR-Steer results if Phase 3 was run
        if phase3_results:
            ir = phase3_results.intervention_results
            steered_preds = [r.steered_output for r in ir]
            steered_golds = [s.gold_answer for s in samples[:len(steered_preds)]]
            steered_m = compute_metrics(steered_preds, steered_golds)
            baseline_comparison["mcr_steer"] = {
                "em": steered_m.get("em", 0),
                "prefix_em": steered_m.get("prefix_em", 0),
                "containment": steered_m.get("containment", 0),
                "f1": steered_m.get("f1", 0),
                "rouge_l": steered_m.get("rouge_l", 0),
                "avg_gold_prob": float(np.mean([r.steered_gold_prob for r in ir])),
                "avg_gold_rank": float(np.mean([r.steered_gold_rank for r in ir])),
                "first_token_acc": float(np.mean([
                    1.0 if r.steered_first_token == r.gold_first_token else 0.0
                    for r in ir
                ])),
                "num_samples": len(ir),
            }

        all_results["baselines"] = baseline_comparison
        all_results["baselines_runtime"] = t1 - t0
        save_results(all_results, os.path.join(run_dir, "results.json"))

        # Print comparison table
        if verbose:
            print(f"\n{'='*70}")
            print(f"  Baseline Comparison Table")
            print(f"{'='*70}")
            print(f"  {'Method':<25} {'EM':>6} {'P-EM':>6} {'Cont':>6} {'F1':>6} {'Rank':>8} {'Prob':>10}")
            print(f"  {'-'*69}")
            for method, m in sorted(baseline_comparison.items()):
                print(f"  {method:<25} {m['em']:>6.3f} {m.get('prefix_em',0):>6.3f} "
                      f"{m.get('containment',0):>6.3f} {m['f1']:>6.3f} "
                      f"{m['avg_gold_rank']:>8.1f} {m['avg_gold_prob']:>10.6f}")

    # ==================================================================
    # ABLATION / CONTROL EXPERIMENTS (optional)
    # ==================================================================
    if args.run_ablations and phase1_results is not None:
        current_step += 1
        if verbose:
            print(f"\n{'='*70}")
            print(f"  [Step {current_step}/{total_steps}] Running Ablation / Control Experiments")
            print(f"{'='*70}")

        t0 = time.time()
        ablation_results = run_all_ablations(
            model, tokenizer, samples, phase1_results, config, verbose,
        )
        t1 = time.time()

        all_results["ablations"] = {
            "random_patching_recovery_rate": ablation_results.random_patching_recovery_rate,
            "random_direction_recovery_rate": ablation_results.random_direction_recovery_rate,
            "no_trigger_accuracy": ablation_results.no_trigger_accuracy,
            "runtime_seconds": t1 - t0,
        }
        save_results(all_results, os.path.join(run_dir, "results.json"))

    # ==================================================================
    # VISUALIZATION
    # ==================================================================
    if verbose:
        print("\nGenerating visualizations...")

    fig_dir = os.path.join(run_dir, "figures")
    generate_all_plots(
        phase1_results, phase2_results, phase3_results,
        tokenizer, fig_dir,
    )

    if verbose:
        print(f"\n{'='*70}")
        print(f"  Experiment complete!")
        print(f"  All outputs saved to: {run_dir}")
        print(f"{'='*70}")

    return all_results


if __name__ == "__main__":
    main()
