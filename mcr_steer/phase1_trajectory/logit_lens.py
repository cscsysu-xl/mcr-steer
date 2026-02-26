"""
Phase 1: Pathological Trajectory Tracking
==========================================

Core idea: Use Logit Lens to trace how the model's internal prediction of the
correct answer token evolves across layers. We expect to discover:
  - An "inverted U-curve": knowledge peaks at intermediate layers (e.g., L16-24)
    but collapses in the final layers (e.g., L28-32).
  - A "Late-layer Suppression Zone" where residual stream is smoothed/formatted.

Experiments:
  1. Logit Lens: Project each layer's hidden state to vocabulary space via the
     unembedding matrix, track rank and probability of the gold token.
  2. SVD Analysis: Decompose residual stream at late layers to show that the
     fact-encoding directions are suppressed (low singular values).
  3. Suppression Zone Detection: Automatically identify the layer range where
     gold token probability drops sharply.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from tqdm import tqdm

from ..utils.model_utils import (
    HiddenStateCapture,
    get_lm_head,
    get_layer_norm,
    get_num_layers,
)


@dataclass
class LogitLensResult:
    """Result of Logit Lens analysis for a single sample."""
    sample_id: str
    num_layers: int
    # Per-layer data for the gold token at the last position
    gold_probs: List[float]        # P(gold_token) at each layer
    gold_ranks: List[int]          # Rank of gold_token at each layer
    top1_probs: List[float]        # P(top1_token) at each layer
    top1_tokens: List[int]         # Top-1 token id at each layer
    gold_logits: List[float]       # Raw logit of gold token at each layer
    # Derived
    peak_layer: int = -1           # Layer where gold_prob is highest
    collapse_layer: int = -1       # Layer where collapse starts
    peak_prob: float = 0.0
    final_prob: float = 0.0
    suppression_ratio: float = 0.0  # peak_prob / final_prob


@dataclass
class SVDAnalysisResult:
    """Result of SVD analysis of the residual stream."""
    sample_id: str
    # Per-layer SVD results
    singular_values: Dict[int, np.ndarray]   # layer -> singular values
    fact_direction_energy: Dict[int, float]  # layer -> energy of fact direction
    total_energy: Dict[int, float]           # layer -> total energy
    # Aggregate
    fact_energy_trajectory: List[float]      # fact direction energy across layers


@dataclass
class Phase1Results:
    """Aggregated Phase 1 results."""
    logit_lens_results: List[LogitLensResult]
    svd_results: Optional[List[SVDAnalysisResult]] = None
    # Aggregate statistics
    avg_peak_layer: float = 0.0
    avg_collapse_layer: float = 0.0
    avg_suppression_ratio: float = 0.0
    suppression_zone: Tuple[int, int] = (0, 0)  # (start, end) layers
    # For Phase 3: the fact direction vectors extracted via SVD
    fact_vectors: Dict[int, torch.Tensor] = field(default_factory=dict)


def logit_lens_single(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    gold_token_id: int,
    layers: Optional[List[int]] = None,
) -> LogitLensResult:
    """
    Run Logit Lens analysis on a single sample.
    For each layer, project the hidden state at the last token position
    through the (optionally layer-normed) unembedding matrix.
    """
    device = input_ids.device
    num_layers = get_num_layers(model)
    if layers is None:
        layers = list(range(num_layers))

    lm_head = get_lm_head(model)
    ln_f = get_layer_norm(model)

    gold_probs = []
    gold_ranks = []
    top1_probs = []
    top1_tokens = []
    gold_logits_list = []

    capture = HiddenStateCapture(model, layers=layers)
    with torch.no_grad(), capture:
        outputs = model(input_ids=input_ids)

    hidden_states = capture.get_states()

    for layer_idx in layers:
        if layer_idx not in hidden_states:
            continue
        h = hidden_states[layer_idx]  # (batch, seq_len, hidden_dim)
        h_last = h[:, -1, :]  # (batch, hidden_dim) — last token position

        # Apply final layer norm if available
        if ln_f is not None:
            h_last = ln_f(h_last)

        # Project to vocabulary
        logits = lm_head(h_last)  # (batch, vocab_size)
        probs = F.softmax(logits, dim=-1)

        # Gold token stats
        gold_prob = probs[0, gold_token_id].item()
        gold_logit = logits[0, gold_token_id].item()

        # Rank of gold token (0-indexed)
        sorted_indices = torch.argsort(logits[0], descending=True)
        rank = (sorted_indices == gold_token_id).nonzero(as_tuple=True)[0].item()

        # Top-1
        top1_idx = sorted_indices[0].item()
        top1_prob = probs[0, top1_idx].item()

        gold_probs.append(gold_prob)
        gold_ranks.append(rank)
        top1_probs.append(top1_prob)
        top1_tokens.append(top1_idx)
        gold_logits_list.append(gold_logit)

    # Find peak and collapse
    if gold_probs:
        peak_idx = int(np.argmax(gold_probs))
        peak_layer = layers[peak_idx]
        peak_prob = gold_probs[peak_idx]
        final_prob = gold_probs[-1]

        # Find collapse: first layer after peak where prob drops below threshold
        collapse_layer = layers[-1]
        if peak_prob > 0:
            threshold = peak_prob * 0.5  # 50% relative drop
            for i in range(peak_idx + 1, len(gold_probs)):
                if gold_probs[i] < threshold:
                    collapse_layer = layers[i]
                    break

        suppression_ratio = peak_prob / max(final_prob, 1e-10)
    else:
        peak_layer = -1
        peak_prob = 0.0
        final_prob = 0.0
        collapse_layer = -1
        suppression_ratio = 0.0

    return LogitLensResult(
        sample_id="",
        num_layers=num_layers,
        gold_probs=gold_probs,
        gold_ranks=gold_ranks,
        top1_probs=top1_probs,
        top1_tokens=top1_tokens,
        gold_logits=gold_logits_list,
        peak_layer=peak_layer,
        collapse_layer=collapse_layer,
        peak_prob=peak_prob,
        final_prob=final_prob,
        suppression_ratio=suppression_ratio,
    )


def svd_analysis(
    model,
    input_ids: torch.Tensor,
    gold_token_id: int,
    layers: Optional[List[int]] = None,
    n_components: int = 50,
) -> Tuple[SVDAnalysisResult, Dict[int, torch.Tensor]]:
    """
    Perform SVD analysis on the residual stream to identify fact-encoding directions.

    Returns the SVD result and a dict of fact vectors (one per layer) that can be
    used for injection in Phase 3.
    """
    num_layers = get_num_layers(model)
    if layers is None:
        # Analyze last 1/3 of layers
        start = num_layers * 2 // 3
        layers = list(range(start, num_layers))

    lm_head = get_lm_head(model)
    ln_f = get_layer_norm(model)

    capture = HiddenStateCapture(model, layers=layers)
    with torch.no_grad(), capture:
        model(input_ids=input_ids)

    hidden_states = capture.get_states()

    # Get the unembedding direction for the gold token
    # This is the "fact direction" in vocabulary space
    unembed_weight = lm_head.weight  # (vocab_size, hidden_dim)
    gold_direction = unembed_weight[gold_token_id].detach().float()  # (hidden_dim,)
    gold_direction = gold_direction / gold_direction.norm()

    singular_values = {}
    fact_direction_energy = {}
    total_energy = {}
    fact_vectors = {}
    fact_energy_trajectory = []

    for layer_idx in layers:
        if layer_idx not in hidden_states:
            continue
        h = hidden_states[layer_idx][:, -1, :].float()  # (1, hidden_dim)

        # Apply layer norm for consistent space
        if ln_f is not None:
            h_normed = ln_f(h.to(next(ln_f.parameters()).dtype)).float()
        else:
            h_normed = h

        # SVD of the hidden state (for batch analysis, we'd collect multiple samples)
        # For single sample, compute the projection onto fact direction
        h_vec = h_normed[0]  # (hidden_dim,)
        fact_projection = torch.dot(h_vec, gold_direction.to(h_vec.device))
        fact_energy = fact_projection.item() ** 2
        total_e = h_vec.norm().item() ** 2

        fact_direction_energy[layer_idx] = fact_energy
        total_energy[layer_idx] = total_e
        fact_energy_trajectory.append(fact_energy / max(total_e, 1e-10))

        # The fact vector at this layer: the component of h along the gold direction
        fact_vec = fact_projection * gold_direction.to(h_vec.device)
        fact_vectors[layer_idx] = fact_vec.detach()

    return SVDAnalysisResult(
        sample_id="",
        singular_values=singular_values,
        fact_direction_energy=fact_direction_energy,
        total_energy=total_energy,
        fact_energy_trajectory=fact_energy_trajectory,
    ), fact_vectors


def batch_svd_analysis(
    model,
    tokenizer,
    samples,
    layers: Optional[List[int]] = None,
    n_components: int = 50,
    max_samples: int = 100,
) -> Tuple[Dict[int, np.ndarray], Dict[int, torch.Tensor]]:
    """
    Collect hidden states from multiple samples for proper SVD analysis.
    Returns singular values per layer and averaged fact vectors.
    """
    num_layers = get_num_layers(model)
    if layers is None:
        start = num_layers * 2 // 3
        layers = list(range(start, num_layers))

    lm_head = get_lm_head(model)
    ln_f = get_layer_norm(model)
    device = next(model.parameters()).device

    # Collect hidden states
    all_hidden = {l: [] for l in layers}
    all_fact_vecs = {l: [] for l in layers}

    from ..data.dataset import tokenize_sample

    for sample in tqdm(samples[:max_samples], desc="Collecting hidden states for SVD"):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)
        gold_token_ids = tok["gold_token_ids"]
        if not gold_token_ids:
            continue
        gold_token_id = gold_token_ids[0]

        capture = HiddenStateCapture(model, layers=layers)
        with torch.no_grad(), capture:
            model(input_ids=input_ids)

        hidden_states = capture.get_states()

        # Gold direction
        unembed_weight = lm_head.weight
        gold_dir = unembed_weight[gold_token_id].detach().float()
        gold_dir = gold_dir / gold_dir.norm()

        for l in layers:
            if l not in hidden_states:
                continue
            h = hidden_states[l][:, -1, :].float()
            if ln_f is not None:
                h = ln_f(h.to(next(ln_f.parameters()).dtype)).float()
            all_hidden[l].append(h[0].cpu())

            # Fact vector
            proj = torch.dot(h[0].cpu(), gold_dir.cpu())
            all_fact_vecs[l].append((proj * gold_dir.cpu()).detach())

    # SVD per layer
    svd_results = {}
    avg_fact_vectors = {}
    for l in layers:
        if not all_hidden[l]:
            continue
        H = torch.stack(all_hidden[l], dim=0)  # (N, hidden_dim)
        H_centered = H - H.mean(dim=0, keepdim=True)
        U, S, Vh = torch.linalg.svd(H_centered, full_matrices=False)
        svd_results[l] = S[:n_components].detach().numpy()

        # Average fact vector
        if all_fact_vecs[l]:
            avg_fv = torch.stack(all_fact_vecs[l], dim=0).mean(dim=0)
            avg_fact_vectors[l] = avg_fv

    return svd_results, avg_fact_vectors


def detect_suppression_zone(
    logit_lens_results: List[LogitLensResult],
    collapse_threshold: float = 0.3,
) -> Tuple[int, int, Dict]:
    """
    Detect the "Late-layer Suppression Zone" from aggregated Logit Lens data.

    Uses the MEDIAN of per-sample peak layers (robust to outliers) rather than
    argmax of the averaged probability curve, which can be skewed by a few
    high-probability samples peaking at the final layers.

    Returns:
        (zone_start, zone_end, statistics)
    """
    if not logit_lens_results:
        return (0, 0, {})

    num_layers = logit_lens_results[0].num_layers

    # Aggregate gold probabilities across all samples
    all_probs = np.zeros((len(logit_lens_results), num_layers))
    for i, result in enumerate(logit_lens_results):
        for j, prob in enumerate(result.gold_probs):
            if j < num_layers:
                all_probs[i, j] = prob

    avg_probs = all_probs.mean(axis=0)  # (num_layers,)

    # ---- KEY FIX: Use per-sample peak statistics instead of argmax on avg curve ----
    sample_peaks = np.array([r.peak_layer for r in logit_lens_results])
    sample_collapses = np.array([r.collapse_layer for r in logit_lens_results])

    # Use median (robust to outliers) for peak and collapse
    peak_layer = int(np.median(sample_peaks))
    median_collapse = int(np.median(sample_collapses))
    peak_prob = avg_probs[peak_layer]

    # Suppression zone starts right after the median collapse layer
    # but at minimum 2 layers after peak to ensure a meaningful zone
    zone_start = max(median_collapse, peak_layer + 2)
    zone_start = min(zone_start, num_layers - 1)

    # Zone end is always the final layer
    zone_end = num_layers - 1

    # Safety: if zone_start >= zone_end, force at least a 2-layer zone
    if zone_start >= zone_end:
        zone_start = max(0, zone_end - 2)

    # Compute per-layer drop rate
    drop_rates = []
    for l in range(1, num_layers):
        if avg_probs[l - 1] > 0:
            drop_rates.append((avg_probs[l] - avg_probs[l - 1]) / avg_probs[l - 1])
        else:
            drop_rates.append(0.0)

    stats = {
        "peak_layer": peak_layer,
        "peak_layer_median": int(np.median(sample_peaks)),
        "peak_layer_mean": float(np.mean(sample_peaks)),
        "peak_layer_std": float(np.std(sample_peaks)),
        "collapse_layer_median": int(np.median(sample_collapses)),
        "peak_prob": float(peak_prob),
        "final_prob": float(avg_probs[-1]),
        "avg_probs_per_layer": avg_probs.tolist(),
        "drop_rates": drop_rates,
        "suppression_ratio_avg": float(
            np.mean([r.suppression_ratio for r in logit_lens_results])
        ),
        "num_suppressed_samples": int(
            sum(1 for r in logit_lens_results if r.suppression_ratio > 2.0)
        ),
    }

    return zone_start, zone_end, stats


def run_phase1(
    model,
    tokenizer,
    samples,
    config=None,
    verbose: bool = True,
) -> Phase1Results:
    """
    Run the complete Phase 1 analysis pipeline.
    """
    from ..data.dataset import tokenize_sample

    device = next(model.parameters()).device
    num_layers = get_num_layers(model)
    layers = list(range(num_layers))

    if verbose:
        print(f"\n{'='*60}")
        print(f"Phase 1: Pathological Trajectory Tracking")
        print(f"Model layers: {num_layers}, Samples: {len(samples)}")
        print(f"{'='*60}\n")

    # --- Step 1: Logit Lens Analysis ---
    if verbose:
        print("[Phase 1.1] Running Logit Lens analysis...")

    logit_lens_results = []
    for sample in tqdm(samples, desc="Logit Lens", disable=not verbose):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)
        gold_token_ids = tok["gold_token_ids"]
        if not gold_token_ids:
            continue

        result = logit_lens_single(
            model, tokenizer, input_ids,
            gold_token_id=gold_token_ids[0],
            layers=layers,
        )
        result.sample_id = sample.id
        logit_lens_results.append(result)

    # --- Step 2: Detect Suppression Zone ---
    if verbose:
        print("[Phase 1.2] Detecting suppression zone...")

    zone_start, zone_end, zone_stats = detect_suppression_zone(
        logit_lens_results,
        collapse_threshold=config.phase1.collapse_threshold if config else 0.3,
    )

    if verbose:
        print(f"  Peak layer: {zone_stats.get('peak_layer', 'N/A')}")
        print(f"  Suppression zone: Layer {zone_start} - {zone_end}")
        print(f"  Avg suppression ratio: {zone_stats.get('suppression_ratio_avg', 0):.2f}")
        print(f"  Samples with suppression (ratio>2): {zone_stats.get('num_suppressed_samples', 0)}/{len(logit_lens_results)}")

    # --- Step 3: SVD Analysis ---
    if verbose:
        print("[Phase 1.3] Running SVD analysis on residual stream...")

    # SVD should cover from well before peak through the suppression zone
    avg_peak = np.mean([r.peak_layer for r in logit_lens_results])
    svd_start = max(0, int(avg_peak) - 4)
    svd_layers = list(range(svd_start, num_layers))
    svd_singular_values, fact_vectors = batch_svd_analysis(
        model, tokenizer, samples,
        layers=svd_layers,
        n_components=config.phase1.svd_components if config else 50,
        max_samples=min(len(samples), 50),
    )

    if verbose:
        print(f"  SVD computed for layers {svd_layers[0]}-{svd_layers[-1]}")
        print(f"  Fact vectors extracted for {len(fact_vectors)} layers")

    # --- Aggregate ---
    avg_peak = np.mean([r.peak_layer for r in logit_lens_results])
    avg_collapse = np.mean([r.collapse_layer for r in logit_lens_results])
    avg_sr = np.mean([r.suppression_ratio for r in logit_lens_results])

    results = Phase1Results(
        logit_lens_results=logit_lens_results,
        avg_peak_layer=avg_peak,
        avg_collapse_layer=avg_collapse,
        avg_suppression_ratio=avg_sr,
        suppression_zone=(zone_start, zone_end),
        fact_vectors={k: v for k, v in fact_vectors.items()},
    )

    if verbose:
        print(f"\n[Phase 1 Complete]")
        print(f"  Average peak layer: {avg_peak:.1f}")
        print(f"  Average collapse layer: {avg_collapse:.1f}")
        print(f"  Average suppression ratio: {avg_sr:.2f}")

    return results
