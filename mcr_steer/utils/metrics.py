"""
Evaluation metrics for MCR-Steer experiments.

Two levels of evaluation:
  1. Token-level: first_token_acc, gold_prob, gold_rank (aligned with single-token steering)
  2. Answer-level: containment, prefix_em, f1, rouge_l (full-text quality)
"""

import re
import string
from collections import Counter
from typing import List, Dict, Optional, Tuple

import numpy as np


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def prefix_exact_match(prediction: str, ground_truth: str) -> float:
    """Check if the beginning of prediction matches the gold answer.
    More lenient than full EM — only requires the generated text to START with
    the gold answer (after normalization). This accounts for models that output
    the correct answer followed by additional explanation."""
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return 0.0
    return float(pred_norm.startswith(gt_norm))


def answer_containment(prediction: str, ground_truth: str) -> float:
    """Check if gold answer appears as a substring in the prediction.
    Case-insensitive, whitespace-normalized."""
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return 0.0
    return float(gt_norm in pred_norm)


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_rouge_l(prediction: str, ground_truth: str) -> float:
    """Compute ROUGE-L F1."""
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 0.0

    # LCS
    m, n = len(gt_tokens), len(pred_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if gt_tokens[i - 1] == pred_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    if lcs_len == 0:
        return 0.0
    prec = lcs_len / n
    rec = lcs_len / m
    return 2 * prec * rec / (prec + rec)


def compute_metrics(
    predictions: List[str],
    ground_truths: List[str],
    metrics: List[str] = None,
) -> Dict[str, float]:
    """Compute evaluation metrics over a list of predictions and ground truths."""
    if metrics is None:
        metrics = ["em", "prefix_em", "containment", "f1", "rouge_l"]

    metric_fns = {
        "em": exact_match,
        "prefix_em": prefix_exact_match,
        "containment": answer_containment,
        "f1": f1_score,
        "rouge_l": compute_rouge_l,
    }

    results = {}
    for metric_name in metrics:
        if metric_name not in metric_fns:
            continue
        fn = metric_fns[metric_name]
        scores = [fn(pred, gt) for pred, gt in zip(predictions, ground_truths)]
        results[metric_name] = np.mean(scores) if scores else 0.0

    return results


def compute_token_level_metrics(
    baseline_gold_probs: List[float],
    baseline_gold_ranks: List[int],
    steered_gold_probs: List[float],
    steered_gold_ranks: List[int],
    baseline_first_tokens: List[int] = None,
    steered_first_tokens: List[int] = None,
    gold_first_tokens: List[int] = None,
) -> Dict[str, float]:
    """
    Token-level metrics that directly measure the steering effect on the
    first generated token — aligned with the single-token intervention mechanism.

    Returns:
        - first_token_acc_baseline: fraction where baseline first token == gold first token
        - first_token_acc_steered: fraction where steered first token == gold first token
        - avg_gold_prob_baseline / avg_gold_prob_steered
        - avg_gold_rank_baseline / avg_gold_rank_steered
        - prob_improved_frac: fraction of samples where gold_prob increased
        - rank_improved_frac: fraction of samples where gold_rank decreased (improved)
        - avg_prob_delta: mean(steered_prob - baseline_prob)
        - avg_rank_delta: mean(baseline_rank - steered_rank)  (positive = improvement)
    """
    n = len(baseline_gold_probs)
    results = {}

    # Prob / rank aggregate
    results["avg_gold_prob_baseline"] = float(np.mean(baseline_gold_probs))
    results["avg_gold_prob_steered"] = float(np.mean(steered_gold_probs))
    results["avg_gold_rank_baseline"] = float(np.mean(baseline_gold_ranks))
    results["avg_gold_rank_steered"] = float(np.mean(steered_gold_ranks))

    # Delta
    prob_deltas = [s - b for b, s in zip(baseline_gold_probs, steered_gold_probs)]
    rank_deltas = [b - s for b, s in zip(baseline_gold_ranks, steered_gold_ranks)]
    results["avg_prob_delta"] = float(np.mean(prob_deltas))
    results["avg_rank_delta"] = float(np.mean(rank_deltas))
    results["median_prob_delta"] = float(np.median(prob_deltas))
    results["median_rank_delta"] = float(np.median(rank_deltas))

    # Fraction improved
    results["prob_improved_frac"] = float(np.mean([1.0 if d > 0 else 0.0 for d in prob_deltas]))
    results["rank_improved_frac"] = float(np.mean([1.0 if d > 0 else 0.0 for d in rank_deltas]))

    # First-token accuracy
    if baseline_first_tokens and steered_first_tokens and gold_first_tokens:
        results["first_token_acc_baseline"] = float(np.mean([
            1.0 if b == g else 0.0
            for b, g in zip(baseline_first_tokens, gold_first_tokens)
        ]))
        results["first_token_acc_steered"] = float(np.mean([
            1.0 if s == g else 0.0
            for s, g in zip(steered_first_tokens, gold_first_tokens)
        ]))

    return results


def recovery_rate(
    baseline_predictions: List[str],
    intervention_predictions: List[str],
    ground_truths: List[str],
    metric: str = "containment",
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute recovery rate: fraction of samples where intervention
    recovers the correct answer that baseline got wrong.

    Default metric changed to 'containment' — more appropriate for free-form
    generation where the answer may be embedded in a longer response.
    """
    metric_fn = {
        "em": exact_match,
        "prefix_em": prefix_exact_match,
        "containment": answer_containment,
        "f1": f1_score,
        "rouge_l": compute_rouge_l,
    }[metric]

    total_baseline_wrong = 0
    recovered = 0

    for base_pred, int_pred, gt in zip(
        baseline_predictions, intervention_predictions, ground_truths
    ):
        base_score = metric_fn(base_pred, gt)
        if base_score < threshold:
            total_baseline_wrong += 1
            int_score = metric_fn(int_pred, gt)
            if int_score >= threshold:
                recovered += 1

    return {
        "total_baseline_failures": total_baseline_wrong,
        "recovered": recovered,
        "recovery_rate": recovered / max(total_baseline_wrong, 1),
    }
