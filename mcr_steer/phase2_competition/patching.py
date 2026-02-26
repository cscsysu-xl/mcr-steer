"""
Phase 2: Competitive Dynamics Analysis
=======================================

Core idea: Explain WHY knowledge collapses in the final layers via:
  1. Activation Patching — transplant "peak layer" activations into the
     "suppression zone" to prove causality.
  2. Villain Neuron Identification — find specific MLP neurons that actively
     suppress fact signals (e.g., neurons that promote generic/refusal tokens).
  3. Mechanistic Competition — prove that fluency/formatting mechanisms
     overpower factual extraction mechanisms in the late layers.

Scientific contribution: "Mechanistic Competition" — the language-modeling
objective's surface-form preference actively suppresses factual extraction.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from tqdm import tqdm

from ..utils.model_utils import (
    HiddenStateCapture,
    ActivationPatcher,
    get_lm_head,
    get_layer_norm,
    get_num_layers,
    get_model_layers,
)


@dataclass
class PatchingResult:
    """Result of activation patching for a single sample."""
    sample_id: str
    gold_token_id: int
    # Baseline (no patching)
    baseline_gold_prob: float
    baseline_gold_rank: int
    baseline_top1_token: int
    # Per-layer patching results
    patched_gold_probs: Dict[int, float]   # target_layer -> recovered gold prob
    patched_gold_ranks: Dict[int, int]     # target_layer -> recovered gold rank
    patched_top1_tokens: Dict[int, int]
    # Recovery
    best_recovery_layer: int = -1
    best_recovery_prob: float = 0.0
    recovery_success: bool = False  # Did patching recover the correct answer?


@dataclass
class VillainNeuron:
    """A single identified villain neuron."""
    layer: int
    neuron_idx: int
    attribution_score: float
    # What this neuron promotes
    top_promoted_tokens: List[Tuple[str, float]]  # (token_str, logit_contribution)
    # What this neuron suppresses
    top_suppressed_tokens: List[Tuple[str, float]]


@dataclass
class Phase2Results:
    """Aggregated Phase 2 results."""
    patching_results: List[PatchingResult]
    villain_neurons: List[VillainNeuron]
    # Aggregate statistics
    avg_recovery_rate: float = 0.0
    avg_recovery_prob: float = 0.0
    competition_scores: Dict[int, float] = field(default_factory=dict)
    # Source and target layers used
    source_layers: List[int] = field(default_factory=list)
    target_layers: List[int] = field(default_factory=list)


def activation_patching_single(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    gold_token_id: int,
    source_layers: List[int],
    target_layers: List[int],
) -> PatchingResult:
    """
    Perform activation patching for a single sample.

    Strategy:
    1. Run a clean forward pass and capture hidden states at source layers (peak zone).
    2. For each target layer (suppression zone), replace the hidden state at the
       last token position with the source layer's hidden state.
    3. Measure if the gold token's probability is recovered.
    """
    device = input_ids.device
    lm_head = get_lm_head(model)
    ln_f = get_layer_norm(model)

    # Step 1: Clean forward pass — capture all states
    all_layers = list(set(source_layers + target_layers))
    capture = HiddenStateCapture(model, layers=all_layers)
    with torch.no_grad(), capture:
        outputs = model(input_ids=input_ids)

    clean_states = capture.get_states()
    # Baseline: final output
    final_logits = outputs.logits[:, -1, :]
    final_probs = F.softmax(final_logits, dim=-1)
    baseline_gold_prob = final_probs[0, gold_token_id].item()
    sorted_ids = torch.argsort(final_logits[0], descending=True)
    baseline_gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()
    baseline_top1 = sorted_ids[0].item()

    # Step 2: For each target layer, patch with best source layer's activation
    # We use the source layer with the highest gold probability
    best_source = source_layers[0]
    best_source_prob = 0.0
    for sl in source_layers:
        if sl in clean_states:
            h = clean_states[sl][:, -1, :]
            if ln_f is not None:
                h_normed = ln_f(h.to(next(ln_f.parameters()).dtype))
            else:
                h_normed = h
            logits = lm_head(h_normed)
            prob = F.softmax(logits, dim=-1)[0, gold_token_id].item()
            if prob > best_source_prob:
                best_source_prob = prob
                best_source = sl

    source_activation = clean_states[best_source][:, -1, :]  # (1, hidden_dim)

    patched_gold_probs = {}
    patched_gold_ranks = {}
    patched_top1_tokens = {}

    for tl in target_layers:
        patcher = ActivationPatcher(model)
        patcher.set_patch(
            layer=tl,
            position=-1,  # last token
            value=source_activation[0],
        )
        with torch.no_grad(), patcher:
            patched_outputs = model(input_ids=input_ids)

        p_logits = patched_outputs.logits[:, -1, :]
        p_probs = F.softmax(p_logits, dim=-1)
        patched_gold_probs[tl] = p_probs[0, gold_token_id].item()
        sorted_p = torch.argsort(p_logits[0], descending=True)
        patched_gold_ranks[tl] = (sorted_p == gold_token_id).nonzero(as_tuple=True)[0].item()
        patched_top1_tokens[tl] = sorted_p[0].item()

    # Find best recovery
    best_tl = max(patched_gold_probs, key=patched_gold_probs.get) if patched_gold_probs else -1
    best_prob = patched_gold_probs.get(best_tl, 0.0)

    return PatchingResult(
        sample_id="",
        gold_token_id=gold_token_id,
        baseline_gold_prob=baseline_gold_prob,
        baseline_gold_rank=baseline_gold_rank,
        baseline_top1_token=baseline_top1,
        patched_gold_probs=patched_gold_probs,
        patched_gold_ranks=patched_gold_ranks,
        patched_top1_tokens=patched_top1_tokens,
        best_recovery_layer=best_tl,
        best_recovery_prob=best_prob,
        recovery_success=(best_prob > baseline_gold_prob * 2 and patched_gold_ranks.get(best_tl, 999) < baseline_gold_rank),
    )


def identify_villain_neurons(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    gold_token_id: int,
    target_layers: List[int],
    top_k: int = 50,
) -> List[VillainNeuron]:
    """
    Identify "villain neurons" — MLP neurons in the suppression zone that
    actively suppress the gold token.

    Method: For each neuron in the MLP of target layers, compute its
    contribution to the output logit of the gold token (via the
    unembedding matrix). Neurons with large NEGATIVE contributions
    are "villains".

    Optimized: uses a SINGLE forward pass to capture all MLP outputs,
    then performs attribution analysis on the captured data.
    """
    device = input_ids.device
    lm_head = get_lm_head(model)
    model_layers = get_model_layers(model)

    unembed_weight = lm_head.weight.detach().float()  # (vocab_size, hidden_dim)
    gold_direction = unembed_weight[gold_token_id]  # (hidden_dim,)

    # Capture all MLP outputs in a single forward pass
    mlp_outputs = {}
    hooks = []

    for layer_idx in target_layers:
        layer = model_layers[layer_idx]
        mlp_module = None
        if hasattr(layer, "mlp"):
            mlp_module = layer.mlp
        elif hasattr(layer, "feed_forward"):
            mlp_module = layer.feed_forward
        else:
            continue

        def make_capture_hook(lidx):
            def capture_mlp(module, input, output):
                if isinstance(output, tuple):
                    mlp_outputs[lidx] = output[0][:, -1, :].detach()
                else:
                    mlp_outputs[lidx] = output[:, -1, :].detach()
            return capture_mlp

        hook = mlp_module.register_forward_hook(make_capture_hook(layer_idx))
        hooks.append(hook)

    with torch.no_grad():
        model(input_ids=input_ids)

    for hook in hooks:
        hook.remove()

    # Now analyze captured MLP outputs (no more forward passes needed)
    villain_candidates = []

    for layer_idx in target_layers:
        if layer_idx not in mlp_outputs:
            continue

        mlp_out = mlp_outputs[layer_idx][0].float()  # (hidden_dim,)

        layer = model_layers[layer_idx]
        mlp_module = layer.mlp if hasattr(layer, "mlp") else getattr(layer, "feed_forward", None)
        if mlp_module is None:
            continue

        down_proj = None
        if hasattr(mlp_module, "down_proj"):
            down_proj = mlp_module.down_proj.weight.detach().float()
        elif hasattr(mlp_module, "c_proj"):
            down_proj = mlp_module.c_proj.weight.detach().float()

        if down_proj is not None and hasattr(mlp_module, "gate_proj"):
            # SwiGLU style — compute per-neuron attribution via unembedding direction
            down_weight = down_proj.to(device)
            neuron_logit_dirs = gold_direction.to(device) @ down_weight  # (intermediate,)
            for ni in torch.argsort(neuron_logit_dirs)[:top_k]:
                ni = ni.item()
                villain_candidates.append({
                    "layer": layer_idx,
                    "neuron_idx": ni,
                    "attribution_score": neuron_logit_dirs[ni].item(),
                })
        elif down_proj is not None:
            # Non-SwiGLU: dimension-level analysis
            contributions = mlp_out * gold_direction.to(mlp_out.device)
            sorted_idx = torch.argsort(contributions)
            for ni in sorted_idx[:top_k]:
                ni = ni.item()
                villain_candidates.append({
                    "layer": layer_idx,
                    "neuron_idx": ni,
                    "attribution_score": contributions[ni].item(),
                })
        else:
            contributions = mlp_out * gold_direction.to(mlp_out.device)
            for ni in range(len(contributions)):
                villain_candidates.append({
                    "layer": layer_idx,
                    "neuron_idx": ni,
                    "attribution_score": contributions[ni].item(),
                })

    # Sort all candidates by attribution score (most negative first)
    villain_candidates.sort(key=lambda x: x["attribution_score"])
    top_villains = villain_candidates[:top_k]

    # Convert to VillainNeuron objects with token analysis
    villains = []
    for vc in top_villains:
        layer_idx = vc["layer"]
        neuron_idx = vc["neuron_idx"]

        # Find what tokens this neuron promotes
        down_proj = None
        mlp_module = model_layers[layer_idx].mlp if hasattr(model_layers[layer_idx], "mlp") else None
        if mlp_module and hasattr(mlp_module, "down_proj"):
            down_proj = mlp_module.down_proj.weight.detach().float()

        top_promoted = []
        top_suppressed = []
        if down_proj is not None and neuron_idx < down_proj.shape[1]:
            neuron_dir = down_proj[:, neuron_idx].to(device)  # (hidden_dim,)
            token_logits = unembed_weight.to(device) @ neuron_dir  # (vocab_size,)
            sorted_tokens = torch.argsort(token_logits, descending=True)
            for ti in sorted_tokens[:5]:
                tok_str = tokenizer.decode([ti.item()])
                top_promoted.append((tok_str, token_logits[ti].item()))
            for ti in sorted_tokens[-5:]:
                tok_str = tokenizer.decode([ti.item()])
                top_suppressed.append((tok_str, token_logits[ti].item()))

        villains.append(VillainNeuron(
            layer=layer_idx,
            neuron_idx=neuron_idx,
            attribution_score=vc["attribution_score"],
            top_promoted_tokens=top_promoted,
            top_suppressed_tokens=top_suppressed,
        ))

    return villains


def compute_competition_score(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    gold_token_id: int,
    layers: List[int],
) -> Dict[int, float]:
    """
    Compute the "mechanistic competition score" at each layer.
    This measures the cosine similarity between:
      - The MLP output direction
      - The gold token's unembedding direction
    A negative score means the MLP is actively fighting against the fact signal.

    Optimized: captures all MLP outputs in a SINGLE forward pass.
    """
    device = input_ids.device
    lm_head = get_lm_head(model)
    model_layers = get_model_layers(model)

    unembed_weight = lm_head.weight.detach().float()
    gold_direction = unembed_weight[gold_token_id].to(device)
    gold_direction = gold_direction / gold_direction.norm()

    # Register hooks for ALL layers in a single forward pass
    mlp_outputs = {}
    hooks = []

    for layer_idx in layers:
        mlp_module = None
        if hasattr(model_layers[layer_idx], "mlp"):
            mlp_module = model_layers[layer_idx].mlp
        elif hasattr(model_layers[layer_idx], "feed_forward"):
            mlp_module = model_layers[layer_idx].feed_forward
        else:
            continue

        def make_capture_hook(lidx):
            def capture_mlp(module, input, output):
                if isinstance(output, tuple):
                    mlp_outputs[lidx] = output[0][:, -1, :].detach()
                else:
                    mlp_outputs[lidx] = output[:, -1, :].detach()
            return capture_mlp

        hook = mlp_module.register_forward_hook(make_capture_hook(layer_idx))
        hooks.append(hook)

    with torch.no_grad():
        model(input_ids=input_ids)

    for hook in hooks:
        hook.remove()

    scores = {}
    for layer_idx, mlp_vec in mlp_outputs.items():
        mlp_vec = mlp_vec[0].float()
        mlp_norm = mlp_vec / (mlp_vec.norm() + 1e-10)
        cos_sim = torch.dot(mlp_norm, gold_direction).item()
        scores[layer_idx] = cos_sim

    return scores


def run_phase2(
    model,
    tokenizer,
    samples,
    phase1_results,
    config=None,
    verbose: bool = True,
) -> Phase2Results:
    """
    Run the complete Phase 2 analysis pipeline.
    Uses Phase 1 results to determine source (peak) and target (suppression) layers.
    """
    from ..data.dataset import tokenize_sample

    device = next(model.parameters()).device
    num_layers = get_num_layers(model)

    # Determine source and target layers from Phase 1
    if config:
        src_range = config.phase2.source_layer_range
        tgt_range = config.phase2.target_layer_range
    else:
        src_range = (0.4, 0.7)
        tgt_range = (0.85, 1.0)

    source_layers = list(range(
        int(num_layers * src_range[0]),
        int(num_layers * src_range[1]),
    ))
    target_layers = list(range(
        int(num_layers * tgt_range[0]),
        num_layers,
    ))

    # Override with Phase 1 detected zone if available
    if phase1_results and phase1_results.suppression_zone[0] > 0:
        zone_start, zone_end = phase1_results.suppression_zone
        peak = int(phase1_results.avg_peak_layer)
        source_layers = list(range(max(0, peak - 3), peak + 3))
        target_layers = list(range(zone_start, zone_end + 1))

    if verbose:
        print(f"\n{'='*60}")
        print(f"Phase 2: Competitive Dynamics Analysis")
        print(f"Source layers (peak zone): {source_layers[0]}-{source_layers[-1]}")
        print(f"Target layers (suppression zone): {target_layers[0]}-{target_layers[-1]}")
        print(f"{'='*60}\n")

    # --- Step 1: Activation Patching ---
    if verbose:
        print("[Phase 2.1] Running Activation Patching...")

    patching_results = []
    for sample in tqdm(samples, desc="Activation Patching", disable=not verbose):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)
        gold_token_ids = tok["gold_token_ids"]
        if not gold_token_ids:
            continue

        result = activation_patching_single(
            model, tokenizer, input_ids,
            gold_token_id=gold_token_ids[0],
            source_layers=source_layers,
            target_layers=target_layers,
        )
        result.sample_id = sample.id
        patching_results.append(result)

    recovery_count = sum(1 for r in patching_results if r.recovery_success)
    avg_recovery_rate = recovery_count / max(len(patching_results), 1)
    avg_recovery_prob = np.mean([r.best_recovery_prob for r in patching_results]) if patching_results else 0.0

    if verbose:
        print(f"  Recovery rate: {recovery_count}/{len(patching_results)} ({avg_recovery_rate:.1%})")
        print(f"  Avg recovered gold prob: {avg_recovery_prob:.4f}")

    # --- Step 2: Villain Neuron Identification ---
    if verbose:
        print("\n[Phase 2.2] Identifying Villain Neurons...")

    all_villains = []
    # Use a subset of samples for neuron analysis (20 is sufficient for ranking)
    analysis_samples = samples[:min(20, len(samples))]
    for sample in tqdm(analysis_samples, desc="Villain Neurons", disable=not verbose):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)
        gold_token_ids = tok["gold_token_ids"]
        if not gold_token_ids:
            continue

        villains = identify_villain_neurons(
            model, tokenizer, input_ids,
            gold_token_id=gold_token_ids[0],
            target_layers=target_layers,
            top_k=config.phase2.top_villain_neurons if config else 50,
        )
        all_villains.extend(villains)

    # Aggregate: find the most consistent villain neurons across samples
    neuron_counts = {}
    neuron_scores = {}
    for v in all_villains:
        key = (v.layer, v.neuron_idx)
        neuron_counts[key] = neuron_counts.get(key, 0) + 1
        neuron_scores[key] = neuron_scores.get(key, 0) + v.attribution_score

    # Sort by frequency * attribution magnitude
    sorted_neurons = sorted(
        neuron_counts.keys(),
        key=lambda k: neuron_counts[k] * abs(neuron_scores[k]),
        reverse=True,
    )

    top_villains = []
    for key in sorted_neurons[:50]:
        # Find the first VillainNeuron with this key
        for v in all_villains:
            if v.layer == key[0] and v.neuron_idx == key[1]:
                top_villains.append(v)
                break

    if verbose and top_villains:
        print(f"  Top villain neurons identified: {len(top_villains)}")
        for v in top_villains[:5]:
            promoted = ", ".join([f"'{t}'" for t, _ in v.top_promoted_tokens[:3]])
            print(f"    Layer {v.layer}, Neuron {v.neuron_idx}: "
                  f"score={v.attribution_score:.4f}, promotes=[{promoted}]")

    # --- Step 3: Competition Scores ---
    if verbose:
        print("\n[Phase 2.3] Computing Mechanistic Competition Scores...")

    all_competition = {l: [] for l in range(num_layers)}
    for sample in tqdm(analysis_samples[:10], desc="Competition", disable=not verbose):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)
        gold_token_ids = tok["gold_token_ids"]
        if not gold_token_ids:
            continue

        scores = compute_competition_score(
            model, tokenizer, input_ids,
            gold_token_id=gold_token_ids[0],
            layers=list(range(num_layers)),
        )
        for l, s in scores.items():
            all_competition[l].append(s)

    avg_competition = {
        l: np.mean(scores) for l, scores in all_competition.items() if scores
    }

    if verbose:
        print(f"  Competition scores computed for {len(avg_competition)} layers")
        if avg_competition:
            min_layer = min(avg_competition, key=avg_competition.get)
            print(f"  Most competitive layer: {min_layer} (score={avg_competition[min_layer]:.4f})")

    return Phase2Results(
        patching_results=patching_results,
        villain_neurons=top_villains,
        avg_recovery_rate=avg_recovery_rate,
        avg_recovery_prob=avg_recovery_prob,
        competition_scores=avg_competition,
        source_layers=source_layers,
        target_layers=target_layers,
    )
