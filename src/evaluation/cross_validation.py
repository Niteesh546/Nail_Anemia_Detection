"""
Cross-validation utilities.

Patient-level stratified group k-fold cross-validation with
per-fold metric tracking and aggregate reporting.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.config import N_CV_FOLDS, RANDOM_SEED
from src.training.metrics import compute_metrics, print_metrics


def run_cross_validation(
    features: np.ndarray,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    model_factory: Callable,
    n_folds: int = N_CV_FOLDS,
    threshold: float = 0.5,
    seed: int = RANDOM_SEED,
) -> dict:
    """Run patient-level stratified group k-fold CV.

    Args:
        features: (N, D) feature matrix.
        labels: (N,) binary labels.
        patient_ids: (N,) patient IDs — ensures no leakage.
        model_factory: Callable that returns an unfitted sklearn estimator.
        n_folds: Number of CV folds.
        threshold: Decision threshold.
        seed: Random seed.

    Returns:
        Dict with 'fold_metrics', 'mean_metrics', 'std_metrics',
        'all_probs', 'all_labels'.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_metrics: list[dict] = []
    all_oof_probs = np.zeros(len(labels))
    all_oof_labels = np.zeros(len(labels))
    processed = np.zeros(len(labels), dtype=bool)

    for fold_idx, (train_idx, val_idx) in enumerate(
        sgkf.split(features, labels, groups=patient_ids)
    ):
        print(f"\n── Fold {fold_idx + 1}/{n_folds} ──")

        X_train, X_val = features[train_idx], features[val_idx]
        y_train, y_val = labels[train_idx], labels[val_idx]

        # Scale per fold
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        # Train
        model = model_factory()
        model.fit(X_train, y_train)

        # Predict
        probs = model.predict_proba(X_val)[:, 1]

        # Store out-of-fold predictions
        all_oof_probs[val_idx] = probs
        all_oof_labels[val_idx] = y_val
        processed[val_idx] = True

        # Compute fold metrics
        metrics = compute_metrics(y_val, probs, threshold=threshold)
        fold_metrics.append(metrics)
        print_metrics(metrics, title=f"Fold {fold_idx + 1}")

        # Per-fold patient-level stats
        val_patients = np.unique(patient_ids[val_idx])
        print(f"  Patients in fold: {len(val_patients)}")

    # ── Aggregate ─────────────────────────────────
    metric_keys = fold_metrics[0].keys()
    mean_metrics = {
        k: np.mean([f[k] for f in fold_metrics])
        for k in metric_keys
        if isinstance(fold_metrics[0][k], (int, float))
    }
    std_metrics = {
        k: np.std([f[k] for f in fold_metrics])
        for k in metric_keys
        if isinstance(fold_metrics[0][k], (int, float))
    }

    print("\n── Mean across folds ──")
    for k in ["auc", "accuracy", "recall", "specificity", "f1"]:
        if k in mean_metrics:
            print(f"  {k:12s}: {mean_metrics[k]:.4f} ± {std_metrics[k]:.4f}")

    return {
        "fold_metrics": fold_metrics,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
        "oof_probs": all_oof_probs[processed],
        "oof_labels": all_oof_labels[processed],
    }
