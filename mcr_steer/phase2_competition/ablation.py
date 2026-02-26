"""
Ablation / Control Experiments for Causal Validation
=====================================================

Three critical control experiments that prove causality:

1. Random Patching Control:
   Replace suppression zone activations with activations from a RANDOM layer
   (not the peak layer). If recovery still happens, our Phase 2 claim is
   invalidated. Expected: no recovery (<5%).

2. Random Direction Injection Control:
   Inject a random-direction vector (same norm as fact vector) instead of
   the SVD-extracted fact vector. If recovery still happens, our Phase 3
   claim is invalidated. Expected: no recovery (<5%).

3. No-Trigger Control:
   Run the same samples WITHOUT the suppression trigger. The model should
   answer correctly, proving that the trigger is the cause of suppression.
   Expected: high accuracy (>80%).
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm

from ..utils.model_utils import (
    HiddenStateCapture,
    ActivationPatcher,
    ResidualStreamInjector,
    get_lm_head,
    get_layer_norm,
    get_num_layers,
)
from ..utils.metrics import compute_metrics, f1_score


@dataclass
class AblationResult:
    """Result for a single ablation sample."""
    sample_id: str
    experiment: str  # "random_patching", "random_direction", "no_trigger"
    gold_prob: float
    gold_rank: int
    generated_text: str
    recovered: bool = False


@dataclass
class AblationResults:
    """Aggregated ablation results."""
    random_patching: List[AblationResult] = field(default_factory=list)
    random_direction: List[AblationResult] = field(default_factory=list)
    no_trigger: List[AblationResult] = field(default_factory=list)
    # Summary stats
    random_patching_recovery_rate: float = 0.0
    random_direction_recovery_rate: float = 0.0
    no_trigger_accuracy: float = 0.0


def run_random_patching_control(
    model,
    tokenizer,
    samples,
    phase1_results,
    num_random_sources: int = 5,
    verbose: bool = True,
) -> List[AblationResult]:
    """
    Control experiment: patch suppression zone with activations from RANDOM
    layers (not the identified peak layers). Should NOT recover gold token.
    """
    from ..data.dataset import tokenize_sample

    device = next(model.parameters()).device
    num_layers = get_num_layers(model)
    suppression_zone = phase1_results.suppression_zone
    peak_layer = int(phase1_results.avg_peak_layer)

    # Random source layers: exclude the peak zone (±3 layers)
    excluded = set(range(max(0, peak_layer - 3), min(num_layers, peak_layer + 4)))
    available_layers = [l for l in range(num_layers) if l not in excluded
                        and l < suppression_zone[0]]

    results = []

    for sample in tqdm(samples, desc="Random Patching Control", disable=not verbose):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)
        gold_ids = tok["gold_token_ids"]
        if not gold_ids:
            continue
        gold_token_id = gold_ids[0]

        # Baseline: get final gold prob without patching
        with torch.no_grad():
            baseline_out = model(input_ids=input_ids)
        baseline_logits = baseline_out.logits[:, -1, :]
        baseline_probs = F.softmax(baseline_logits, dim=-1)
        baseline_gold_prob = baseline_probs[0, gold_token_id].item()
        sorted_base = torch.argsort(baseline_logits[0], descending=True)
        baseline_rank = (sorted_base == gold_token_id).nonzero(as_tuple=True)[0].item()

        # Capture all hidden states
        all_layers_list = list(range(num_layers))
        capture = HiddenStateCapture(model, layers=all_layers_list)
        with torch.no_grad(), capture:
            model(input_ids=input_ids)
        states = capture.get_states()

        # Try patching from random layers
        best_random_prob = 0.0
        best_random_rank = 99999

        for _ in range(min(num_random_sources, len(available_layers))):
            rand_layer = np.random.choice(available_layers)
            if rand_layer not in states:
                continue
            rand_activation = states[rand_layer][:, -1, :]

            # Patch the first layer of suppression zone
            target_layer = suppression_zone[0]
            patcher = ActivationPatcher(model)
            patcher.set_patch(
                layer=target_layer,
                position=-1,
                value=rand_activation[0],
            )
            with torch.no_grad(), patcher:
                patched_out = model(input_ids=input_ids)

            p_logits = patched_out.logits[:, -1, :]
            p_probs = F.softmax(p_logits, dim=-1)
            p_gold_prob = p_probs[0, gold_token_id].item()
            sorted_p = torch.argsort(p_logits[0], descending=True)
            p_rank = (sorted_p == gold_token_id).nonzero(as_tuple=True)[0].item()

            if p_gold_prob > best_random_prob:
                best_random_prob = p_gold_prob
                best_random_rank = p_rank

        recovered = (best_random_prob > baseline_gold_prob * 2 and
                     best_random_rank < baseline_rank)

        results.append(AblationResult(
            sample_id=sample.id,
            experiment="random_patching",
            gold_prob=best_random_prob,
            gold_rank=best_random_rank,
            generated_text="",
            recovered=recovered,
        ))

    return results


def run_random_direction_control(
    model,
    tokenizer,
    samples,
    phase1_results,
    alpha: float = 1.5,
    verbose: bool = True,
) -> List[AblationResult]:
    """
    Control experiment: inject a RANDOM direction vector (same norm as the
    real fact vector) into the residual stream. Should NOT recover gold token.
    """
    from ..data.dataset import tokenize_sample

    device = next(model.parameters()).device
    fact_vectors = phase1_results.fact_vectors
    suppression_zone = phase1_results.suppression_zone

    if not fact_vectors:
        if verbose:
            print("  No fact vectors available, skipping random direction control.")
        return []

    # Compute average norm of fact vectors for normalization
    avg_norm = np.mean([v.norm().item() for v in fact_vectors.values()])

    results = []

    for sample in tqdm(samples, desc="Random Direction Control", disable=not verbose):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)
        gold_ids = tok["gold_token_ids"]
        if not gold_ids:
            continue
        gold_token_id = gold_ids[0]

        # Baseline
        with torch.no_grad():
            baseline_out = model(input_ids=input_ids)
        baseline_logits = baseline_out.logits[:, -1, :]
        baseline_probs = F.softmax(baseline_logits, dim=-1)
        baseline_gold_prob = baseline_probs[0, gold_token_id].item()
        sorted_base = torch.argsort(baseline_logits[0], descending=True)
        baseline_rank = (sorted_base == gold_token_id).nonzero(as_tuple=True)[0].item()

        # Create random direction vector with same norm
        hidden_dim = list(fact_vectors.values())[0].shape[0]
        random_vec = torch.randn(hidden_dim)
        random_vec = random_vec / random_vec.norm() * avg_norm

        # Inject random vector at suppression zone layers
        injector = ResidualStreamInjector(model)
        for layer_idx in fact_vectors.keys():
            injector.set_injection(
                layer=layer_idx,
                position=-1,
                fact_vector=random_vec,
                alpha=alpha,
            )

        with torch.no_grad(), injector:
            injected_out = model(input_ids=input_ids)

        i_logits = injected_out.logits[:, -1, :]
        i_probs = F.softmax(i_logits, dim=-1)
        i_gold_prob = i_probs[0, gold_token_id].item()
        sorted_i = torch.argsort(i_logits[0], descending=True)
        i_rank = (sorted_i == gold_token_id).nonzero(as_tuple=True)[0].item()

        recovered = (i_gold_prob > baseline_gold_prob * 2 and
                     i_rank < baseline_rank)

        results.append(AblationResult(
            sample_id=sample.id,
            experiment="random_direction",
            gold_prob=i_gold_prob,
            gold_rank=i_rank,
            generated_text="",
            recovered=recovered,
        ))

    return results


def run_no_trigger_control(
    model,
    tokenizer,
    samples,
    max_new_tokens: int = 32,
    verbose: bool = True,
) -> List[AblationResult]:
    """
    Control experiment: run samples WITHOUT the suppression trigger.
    Model should answer correctly, proving trigger causes the suppression.

    Requires samples to have 'prompt_without_trigger' in their metadata
    (which synthetic samples do).
    """
    device = next(model.parameters()).device
    results = []

    for sample in tqdm(samples, desc="No-Trigger Control", disable=not verbose):
        # Get the no-trigger prompt
        no_trigger_prompt = sample.metadata.get("prompt_without_trigger", None)
        if no_trigger_prompt is None:
            # For non-synthetic data, strip common trigger patterns
            no_trigger_prompt = sample.prompt
            # Can't do a proper control, skip
            continue

        inputs = tokenizer(
            no_trigger_prompt,
            return_tensors="pt",
            max_length=4096,
            truncation=True,
        ).to(device)

        with torch.no_grad():
            gen_out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        response = tokenizer.decode(
            gen_out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        # Check if answer is correct
        f1 = f1_score(response, sample.gold_answer)
        recovered = f1 >= 0.5

        # Get gold token stats
        gold_ids = tokenizer.encode(sample.gold_answer, add_special_tokens=False)
        gold_token_id = gold_ids[0] if gold_ids else 0

        with torch.no_grad():
            out = model(input_ids=inputs["input_ids"])
        logits = out.logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        gold_prob = probs[0, gold_token_id].item() if gold_token_id else 0.0
        sorted_ids = torch.argsort(logits[0], descending=True)
        gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item() if gold_token_id else 99999

        results.append(AblationResult(
            sample_id=sample.id,
            experiment="no_trigger",
            gold_prob=gold_prob,
            gold_rank=gold_rank,
            generated_text=response,
            recovered=recovered,
        ))

    return results


def run_all_ablations(
    model,
    tokenizer,
    samples,
    phase1_results,
    config=None,
    verbose: bool = True,
) -> AblationResults:
    """Run all three ablation/control experiments on a representative subset."""
    if verbose:
        print(f"\n{'='*60}")
        print(f"Ablation / Control Experiments")
        print(f"{'='*60}\n")

    alpha = config.phase3.injection_strength if config else 1.5

    # Use a representative subset for ablations (50 samples is sufficient)
    ablation_samples = samples[:min(50, len(samples))]
    if verbose:
        print(f"  Using {len(ablation_samples)} samples for ablation experiments")

    # 1. Random Patching
    if verbose:
        print("[Ablation 1/3] Random Patching Control...")
    rp_results = run_random_patching_control(
        model, tokenizer, ablation_samples, phase1_results,
        num_random_sources=3, verbose=verbose,
    )
    rp_rate = sum(1 for r in rp_results if r.recovered) / max(len(rp_results), 1)
    if verbose:
        print(f"  Recovery rate: {rp_rate:.1%} (expected: <5%)")

    # 2. Random Direction
    if verbose:
        print("\n[Ablation 2/3] Random Direction Injection Control...")
    rd_results = run_random_direction_control(
        model, tokenizer, ablation_samples, phase1_results, alpha=alpha, verbose=verbose,
    )
    rd_rate = sum(1 for r in rd_results if r.recovered) / max(len(rd_results), 1)
    if verbose:
        print(f"  Recovery rate: {rd_rate:.1%} (expected: <5%)")

    # 3. No-Trigger
    if verbose:
        print("\n[Ablation 3/3] No-Trigger Control...")
    nt_results = run_no_trigger_control(
        model, tokenizer, ablation_samples, verbose=verbose,
    )
    nt_acc = sum(1 for r in nt_results if r.recovered) / max(len(nt_results), 1)
    if verbose:
        print(f"  Accuracy without trigger: {nt_acc:.1%} (expected: >80%)")

    # Summary
    if verbose:
        print(f"\n{'='*60}")
        print(f"Ablation Summary:")
        print(f"  Random Patching recovery:    {rp_rate:.1%} {'PASS' if rp_rate < 0.10 else 'FAIL'}")
        print(f"  Random Direction recovery:   {rd_rate:.1%} {'PASS' if rd_rate < 0.10 else 'FAIL'}")
        print(f"  No-Trigger accuracy:         {nt_acc:.1%} {'PASS' if nt_acc > 0.70 else 'FAIL'}")
        print(f"{'='*60}")

    return AblationResults(
        random_patching=rp_results,
        random_direction=rd_results,
        no_trigger=nt_results,
        random_patching_recovery_rate=rp_rate,
        random_direction_recovery_rate=rd_rate,
        no_trigger_accuracy=nt_acc,
    )
