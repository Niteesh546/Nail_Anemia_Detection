"""
Evaluation metrics for anemia detection.

Provides both image-level and patient-level metrics, with emphasis on
recall (sensitivity) for medical screening.
"""

from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute a comprehensive set of classification metrics.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_prob: Predicted probabilities for the positive class.
        threshold: Decision threshold.

    Returns:
        Dict of metric name → value.
    """
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {}

    # AUC (handle single-class edge case)
    try:
        metrics["auc"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        metrics["auc"] = 0.0

    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
    metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)
    metrics["threshold"] = threshold

    # Specificity = TN / (TN + FP)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics["tp"] = int(tp)
    metrics["fp"] = int(fp)
    metrics["tn"] = int(tn)
    metrics["fn"] = int(fn)

    return metrics


def print_metrics(metrics: dict[str, float], title: str = "Evaluation") -> None:
    """Pretty-print a metrics dictionary."""
    print(f"\n── {title} ──")
    print(f"  AUC         : {metrics.get('auc', 0):.4f}")
    print(f"  Accuracy    : {metrics.get('accuracy', 0):.4f}")
    print(f"  Recall      : {metrics.get('recall', 0):.4f}")
    print(f"  Precision   : {metrics.get('precision', 0):.4f}")
    print(f"  Specificity : {metrics.get('specificity', 0):.4f}")
    print(f"  F1          : {metrics.get('f1', 0):.4f}")
    print(f"  Threshold   : {metrics.get('threshold', 0.5):.4f}")
    if "tp" in metrics:
        print(
            f"  Confusion   : TP={metrics['tp']}  FP={metrics['fp']}  "
            f"TN={metrics['tn']}  FN={metrics['fn']}"
        )


def find_threshold_for_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Find the threshold that achieves at least *target_recall*.

    Searches from low to high threshold, returning the highest threshold
    that still meets the recall target (maximises specificity).

    Args:
        y_true: Ground-truth labels.
        y_prob: Predicted probabilities.
        target_recall: Minimum recall to achieve.

    Returns:
        (threshold, metrics_at_threshold).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    best_threshold = 0.0
    best_metrics: dict[str, float] = {}

    for t in np.linspace(0.01, 0.99, 500):
        m = compute_metrics(y_true, y_prob, threshold=t)
        if m["recall"] >= target_recall:
            if t > best_threshold:
                best_threshold = t
                best_metrics = m

    # If no threshold meets the target, use the lowest
    if not best_metrics:
        best_threshold = 0.01
        best_metrics = compute_metrics(y_true, y_prob, threshold=best_threshold)

    return best_threshold, best_metrics


def classification_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> str:
    """Return sklearn's classification report as a string."""
    y_pred = (y_prob >= threshold).astype(int)
    return classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "Anemic"],
        digits=4,
    )
