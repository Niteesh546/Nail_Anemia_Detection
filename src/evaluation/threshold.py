"""
Threshold optimisation.

Provides several strategies for choosing the optimal decision threshold:
- Maximise recall (for screening)
- Maximise F1
- Maximise Youden's J statistic (balanced)
- Target-recall search
"""

import numpy as np
from sklearn.metrics import roc_curve

from src.training.metrics import compute_metrics


def optimize_threshold_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 1.0,
) -> tuple[float, dict]:
    """Find the highest threshold achieving at least *target_recall*.

    Returns:
        (best_threshold, metrics_at_threshold).
    """
    best_threshold = 0.0
    best_metrics: dict = {}

    for t in np.linspace(0.001, 0.999, 2000):
        m = compute_metrics(y_true, y_prob, threshold=t)
        if m["recall"] >= target_recall and t > best_threshold:
            best_threshold = t
            best_metrics = m

    if not best_metrics:
        best_threshold = 0.001
        best_metrics = compute_metrics(y_true, y_prob, threshold=best_threshold)

    return best_threshold, best_metrics


def optimize_threshold_f1(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, dict]:
    """Find the threshold that maximises F1 score."""
    best_f1 = 0.0
    best_threshold = 0.5
    best_metrics: dict = {}

    for t in np.linspace(0.01, 0.99, 1000):
        m = compute_metrics(y_true, y_prob, threshold=t)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_threshold = t
            best_metrics = m

    return best_threshold, best_metrics


def optimize_threshold_youden(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, dict]:
    """Find the threshold that maximises Youden's J statistic.

    J = Sensitivity + Specificity - 1
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_threshold = float(thresholds[best_idx])
    best_metrics = compute_metrics(y_true, y_prob, threshold=best_threshold)
    return best_threshold, best_metrics


def threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_points: int = 100,
) -> list[dict]:
    """Compute metrics across a range of thresholds.

    Useful for generating threshold-vs-metric curves.

    Returns:
        List of metric dicts, one per threshold.
    """
    results = []
    for t in np.linspace(0.01, 0.99, n_points):
        m = compute_metrics(y_true, y_prob, threshold=t)
        results.append(m)
    return results
