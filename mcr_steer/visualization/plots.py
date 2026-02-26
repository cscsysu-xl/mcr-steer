"""
Visualization module for MCR-Steer experiments.
Generates publication-quality figures for all three phases.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from typing import Dict, List, Optional, Tuple

# Use non-interactive backend for server environments
matplotlib.use("Agg")
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_logit_lens_trajectory(
    phase1_results,
    output_path: str,
    title: str = "Logit Lens: Internal Knowledge Trajectory",
):
    """
    Plot the aggregate Logit Lens trajectory showing the inverted U-curve.
    Gold token probability peaks at intermediate layers then collapses.
    """
    results = phase1_results.logit_lens_results
    if not results:
        return

    num_layers = results[0].num_layers
    all_gold_probs = np.array([r.gold_probs for r in results if len(r.gold_probs) == num_layers])
    all_top1_probs = np.array([r.top1_probs for r in results if len(r.top1_probs) == num_layers])

    if len(all_gold_probs) == 0:
        return

    gold_mean = all_gold_probs.mean(axis=0)
    gold_std = all_gold_probs.std(axis=0)
    top1_mean = all_top1_probs.mean(axis=0)

    layers = np.arange(num_layers)

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # Gold token trajectory
    ax.plot(layers, gold_mean, color="#2196F3", linewidth=2.5, label="Gold Token (Avg.)", zorder=3)
    ax.fill_between(layers, gold_mean - gold_std, gold_mean + gold_std,
                    alpha=0.2, color="#2196F3", label="95% CI")

    # Top-1 generated token trajectory
    ax.plot(layers, top1_mean, color="#F44336", linewidth=2.0, linestyle="--",
            label="Top-1 Generated (Avg.)", zorder=2)

    # Mark suppression zone
    zone_start, zone_end = phase1_results.suppression_zone
    if zone_start < zone_end:
        ax.axvspan(zone_start, zone_end, alpha=0.1, color="red",
                   label=f"Suppression Zone (L{zone_start}-{zone_end})")

    # Mark peak
    peak_layer = int(np.argmax(gold_mean))
    ax.axvline(x=peak_layer, color="green", linestyle=":", alpha=0.7,
               label=f"Internal Recognition Peak (L{peak_layer})")

    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Internal Probability (Softmax)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.set_xlim(0, num_layers - 1)
    ax.set_ylim(0, min(1.0, gold_mean.max() * 1.5))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_logit_lens_heatmap(
    phase1_results,
    tokenizer,
    output_path: str,
    num_samples: int = 20,
    title: str = "Logit Lens: Per-Sample Gold Token Rank Across Layers",
):
    """
    Heatmap showing gold token rank at each layer for multiple samples.
    """
    results = phase1_results.logit_lens_results[:num_samples]
    if not results:
        return

    num_layers = results[0].num_layers
    rank_matrix = np.array([r.gold_ranks for r in results if len(r.gold_ranks) == num_layers])

    if len(rank_matrix) == 0:
        return

    fig, ax = plt.subplots(1, 1, figsize=(14, max(6, num_samples * 0.3)))

    # Log-scale the ranks for better visualization
    rank_display = np.log10(rank_matrix + 1)

    im = ax.imshow(rank_display, aspect="auto", cmap="RdYlGn_r",
                   interpolation="nearest")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Sample Index")
    ax.set_title(title)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("log10(Rank + 1)")

    # Mark suppression zone
    zone_start, zone_end = phase1_results.suppression_zone
    if zone_start < zone_end:
        ax.axvline(x=zone_start, color="red", linewidth=2, linestyle="--")
        ax.axvline(x=zone_end, color="red", linewidth=2, linestyle="--")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_svd_energy_trajectory(
    svd_singular_values: Dict[int, np.ndarray],
    suppression_zone: Tuple[int, int],
    output_path: str,
    title: str = "SVD: Singular Value Spectrum Across Layers",
):
    """
    Plot how the singular value spectrum changes across layers,
    showing that the residual stream is being "flattened" in the suppression zone.
    """
    if not svd_singular_values:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Singular value spectra for selected layers
    ax = axes[0]
    layer_indices = sorted(svd_singular_values.keys())
    colors = plt.cm.viridis(np.linspace(0, 1, len(layer_indices)))

    for i, l in enumerate(layer_indices):
        sv = svd_singular_values[l]
        if len(sv) > 0:
            ax.plot(np.arange(len(sv)), sv / sv[0], color=colors[i],
                    label=f"Layer {l}", alpha=0.7)

    ax.set_xlabel("Singular Value Index")
    ax.set_ylabel("Normalized Singular Value")
    ax.set_title("Singular Value Spectrum")
    ax.legend(fontsize=8, ncol=2)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    # Right: Effective rank (number of significant SV) per layer
    ax = axes[1]
    effective_ranks = []
    for l in layer_indices:
        sv = svd_singular_values[l]
        if len(sv) > 0:
            # Effective rank = (sum(sv))^2 / sum(sv^2)
            eff_rank = (sv.sum() ** 2) / (sv ** 2).sum()
            effective_ranks.append(eff_rank)
        else:
            effective_ranks.append(0)

    ax.plot(layer_indices, effective_ranks, "o-", color="#4CAF50", linewidth=2)
    ax.axvspan(suppression_zone[0], suppression_zone[1], alpha=0.1, color="red",
               label="Suppression Zone")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Effective Rank")
    ax.set_title("Residual Stream Effective Rank")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_activation_patching(
    phase2_results,
    output_path: str,
    title: str = "Activation Patching: Recovery Analysis",
):
    """
    Plot activation patching results showing recovery rates at each target layer.
    """
    results = phase2_results.patching_results
    if not results:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Per-target-layer recovery probability
    ax = axes[0]
    target_layers = phase2_results.target_layers
    if not target_layers:
        return

    avg_probs = {tl: [] for tl in target_layers}
    for r in results:
        for tl in target_layers:
            if tl in r.patched_gold_probs:
                avg_probs[tl].append(r.patched_gold_probs[tl])

    mean_probs = [np.mean(avg_probs[tl]) if avg_probs[tl] else 0 for tl in target_layers]
    baseline_mean = np.mean([r.baseline_gold_prob for r in results])

    ax.bar(target_layers, mean_probs, color="#4CAF50", alpha=0.7, label="Patched Gold Prob")
    ax.axhline(y=baseline_mean, color="red", linestyle="--", label=f"Baseline ({baseline_mean:.4f})")
    ax.set_xlabel("Target Layer (Patched)")
    ax.set_ylabel("Gold Token Probability")
    ax.set_title("Recovery by Target Layer")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: Recovery success distribution
    ax = axes[1]
    baseline_probs = [r.baseline_gold_prob for r in results]
    recovered_probs = [r.best_recovery_prob for r in results]

    ax.scatter(baseline_probs, recovered_probs, alpha=0.5, s=20, color="#2196F3")
    max_val = max(max(baseline_probs), max(recovered_probs)) * 1.1
    ax.plot([0, max_val], [0, max_val], "k--", alpha=0.3, label="No change")
    ax.set_xlabel("Baseline Gold Prob")
    ax.set_ylabel("Best Recovered Gold Prob")
    ax.set_title(f"Recovery Scatter (Rate: {phase2_results.avg_recovery_rate:.1%})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_competition_scores(
    phase2_results,
    suppression_zone: Tuple[int, int],
    output_path: str,
    title: str = "Mechanistic Competition: MLP vs. Fact Direction",
):
    """
    Plot the competition score (cosine similarity between MLP output and
    gold unembedding direction) across layers.
    """
    scores = phase2_results.competition_scores
    if not scores:
        return

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    layers = sorted(scores.keys())
    values = [scores[l] for l in layers]

    # Color by sign
    colors = ["#4CAF50" if v >= 0 else "#F44336" for v in values]
    ax.bar(layers, values, color=colors, alpha=0.7)

    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axvspan(suppression_zone[0], suppression_zone[1], alpha=0.1, color="red",
               label="Suppression Zone")

    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Cosine Similarity (MLP output vs. Gold Direction)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_villain_neurons(
    phase2_results,
    tokenizer,
    output_path: str,
    top_n: int = 20,
    title: str = "Top Villain Neurons",
):
    """
    Plot the top villain neurons showing their attribution scores
    and promoted tokens.
    """
    villains = phase2_results.villain_neurons[:top_n]
    if not villains:
        return

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    labels = [f"L{v.layer}_N{v.neuron_idx}" for v in villains]
    scores = [v.attribution_score for v in villains]

    y_pos = np.arange(len(labels))
    colors = ["#F44336" if s < 0 else "#4CAF50" for s in scores]

    ax.barh(y_pos, scores, color=colors, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Attribution Score (negative = suppressive)")
    ax.set_title(title)
    ax.invert_yaxis()
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3)

    # Add promoted token annotations
    for i, v in enumerate(villains):
        if v.top_promoted_tokens:
            tokens_str = ", ".join([f"'{t}'" for t, _ in v.top_promoted_tokens[:2]])
            ax.annotate(tokens_str, (scores[i], y_pos[i]),
                       fontsize=7, va="center", ha="left" if scores[i] < 0 else "right")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_curvature_profiles(
    phase3_results,
    suppression_zone: Tuple[int, int],
    output_path: str,
    num_samples: int = 5,
    title: str = "Residual Stream Curvature (Path Fracture Detection)",
):
    """
    Plot curvature profiles showing fracture detection.
    """
    profiles = phase3_results.curvature_profiles
    if not profiles:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Individual curvature profiles
    ax = axes[0]
    for i, profile in enumerate(profiles[:num_samples]):
        if profile.curvatures:
            layers = np.arange(1, len(profile.curvatures) + 1)
            ax.plot(layers, profile.curvatures, alpha=0.6, linewidth=1.5,
                    label=f"Sample {profile.sample_id}")
            # Mark fractures
            for fl in profile.fracture_layers:
                idx = fl - 1
                if 0 <= idx < len(profile.curvatures):
                    ax.scatter([fl], [profile.curvatures[idx]],
                              color="red", s=50, zorder=5)

    ax.axhline(y=phase3_results.curvature_threshold, color="red",
               linestyle="--", label=f"Threshold ({phase3_results.curvature_threshold:.3f})")
    ax.axvspan(suppression_zone[0], suppression_zone[1], alpha=0.1, color="red")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Curvature (1 - cos(v_l, v_{l-1}))")
    ax.set_title("Per-Sample Curvature")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: Aggregate curvature
    ax = axes[1]
    all_curvatures = np.array([p.curvatures for p in profiles
                               if len(p.curvatures) > 0])
    if len(all_curvatures) > 0:
        # Pad to same length if needed
        max_len = max(len(c) for c in [p.curvatures for p in profiles if p.curvatures])
        padded = np.full((len(profiles), max_len), np.nan)
        for i, p in enumerate(profiles):
            if p.curvatures:
                padded[i, :len(p.curvatures)] = p.curvatures

        mean_curv = np.nanmean(padded, axis=0)
        std_curv = np.nanstd(padded, axis=0)
        layers = np.arange(1, len(mean_curv) + 1)

        ax.plot(layers, mean_curv, color="#FF9800", linewidth=2.5, label="Mean Curvature")
        ax.fill_between(layers, mean_curv - std_curv, mean_curv + std_curv,
                        alpha=0.2, color="#FF9800")

    ax.axhline(y=phase3_results.curvature_threshold, color="red",
               linestyle="--", label=f"Threshold")
    ax.axvspan(suppression_zone[0], suppression_zone[1], alpha=0.1, color="red",
               label="Suppression Zone")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Curvature")
    ax.set_title("Aggregate Curvature Profile")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_intervention_comparison(
    phase3_results,
    output_path: str,
    title: str = "MCR-Steer: Baseline vs. Steered Comparison",
):
    """
    Plot comparison between baseline and steered outputs.
    """
    results = phase3_results.intervention_results
    if not results:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Left: Probability improvement histogram
    ax = axes[0]
    improvements = [r.prob_improvement for r in results]
    ax.hist(improvements, bins=50, color="#4CAF50", alpha=0.7, edgecolor="black")
    ax.axvline(x=0, color="red", linestyle="--")
    ax.set_xlabel("Probability Improvement")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Prob Improvement")
    ax.grid(True, alpha=0.3)

    # Middle: Rank improvement scatter
    ax = axes[1]
    baseline_ranks = [r.baseline_gold_rank for r in results]
    steered_ranks = [r.steered_gold_rank for r in results]
    ax.scatter(baseline_ranks, steered_ranks, alpha=0.5, s=20, color="#2196F3")
    max_rank = max(max(baseline_ranks), max(steered_ranks)) * 1.1
    ax.plot([0, max_rank], [0, max_rank], "k--", alpha=0.3)
    ax.set_xlabel("Baseline Gold Rank")
    ax.set_ylabel("Steered Gold Rank")
    ax.set_title("Rank Comparison (below diagonal = improved)")
    ax.grid(True, alpha=0.3)

    # Right: Summary bar chart
    ax = axes[2]
    categories = ["Fracture\nDetected", "Recovery\nSuccess", "Prob\nImproved"]
    fracture_pct = phase3_results.fracture_detection_rate * 100
    recovery_pct = phase3_results.intervention_recovery_rate * 100
    improved_pct = sum(1 for r in results if r.prob_improvement > 0) / max(len(results), 1) * 100

    bars = ax.bar(categories, [fracture_pct, recovery_pct, improved_pct],
                  color=["#FF9800", "#4CAF50", "#2196F3"], alpha=0.7)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Intervention Summary")
    ax.set_ylim(0, 100)

    for bar, val in zip(bars, [fracture_pct, recovery_pct, improved_pct]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")

    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  Saved: {output_path}")


def generate_all_plots(
    phase1_results,
    phase2_results,
    phase3_results,
    tokenizer,
    output_dir: str,
    svd_singular_values: Optional[Dict] = None,
):
    """Generate all visualization plots."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nGenerating visualizations in {output_dir}/")

    suppression_zone = phase1_results.suppression_zone if phase1_results else (0, 0)

    # Phase 1 plots
    if phase1_results:
        plot_logit_lens_trajectory(
            phase1_results,
            os.path.join(output_dir, "phase1_logit_lens_trajectory.png"),
        )
        plot_logit_lens_heatmap(
            phase1_results, tokenizer,
            os.path.join(output_dir, "phase1_logit_lens_heatmap.png"),
        )
        if svd_singular_values:
            plot_svd_energy_trajectory(
                svd_singular_values, suppression_zone,
                os.path.join(output_dir, "phase1_svd_spectrum.png"),
            )

    # Phase 2 plots
    if phase2_results:
        plot_activation_patching(
            phase2_results,
            os.path.join(output_dir, "phase2_activation_patching.png"),
        )
        plot_competition_scores(
            phase2_results, suppression_zone,
            os.path.join(output_dir, "phase2_competition_scores.png"),
        )
        plot_villain_neurons(
            phase2_results, tokenizer,
            os.path.join(output_dir, "phase2_villain_neurons.png"),
        )

    # Phase 3 plots
    if phase3_results:
        plot_curvature_profiles(
            phase3_results, suppression_zone,
            os.path.join(output_dir, "phase3_curvature_profiles.png"),
        )
        plot_intervention_comparison(
            phase3_results,
            os.path.join(output_dir, "phase3_intervention_comparison.png"),
        )

    print(f"All visualizations saved to {output_dir}/")
