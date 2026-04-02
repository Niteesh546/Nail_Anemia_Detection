"""
Ensemble methods for anemia classification.

Wraps scikit-learn's VotingClassifier and provides patient-level
aggregation of per-image predictions.
"""

from typing import Optional

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier as SklearnMLP

from src.config import ENSEMBLE_ESTIMATORS, RANDOM_SEED


def build_ensemble(seed: int = RANDOM_SEED) -> VotingClassifier:
    """Construct the default soft-voting ensemble.

    The ensemble combines:
    - Logistic Regression (balanced class weight, low C for regularisation)
    - Random Forest (balanced class weight, 200 trees)
    - Gradient Boosting (200 estimators)

    Returns:
        Unfitted VotingClassifier.
    """
    lr = LogisticRegression(
        C=ENSEMBLE_ESTIMATORS["lr_C"],
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
    )
    rf = RandomForestClassifier(
        n_estimators=ENSEMBLE_ESTIMATORS["rf_n_estimators"],
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=ENSEMBLE_ESTIMATORS["gb_n_estimators"],
        learning_rate=0.1,
        max_depth=3,
        random_state=seed,
    )

    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("gb", gb)],
        voting="soft",
    )
    return ensemble


def build_extended_ensemble(seed: int = RANDOM_SEED) -> VotingClassifier:
    """Extended ensemble that also includes an MLP and extra RF variant."""
    lr = LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=1000, random_state=seed
    )
    rf1 = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1
    )
    rf2 = RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample",
        max_depth=10, random_state=seed + 1, n_jobs=-1
    )
    gb = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=3, random_state=seed
    )
    mlp = SklearnMLP(
        hidden_layer_sizes=(128, 64),
        max_iter=500,
        early_stopping=True,
        random_state=seed,
    )

    return VotingClassifier(
        estimators=[("lr", lr), ("rf1", rf1), ("rf2", rf2), ("gb", gb), ("mlp", mlp)],
        voting="soft",
    )


def aggregate_patient_predictions(
    image_probs: np.ndarray,
    patient_ids: np.ndarray,
    method: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-image probabilities to per-patient predictions.

    Args:
        image_probs: (N_images,) array of anemia probabilities.
        patient_ids: (N_images,) array of patient IDs.
        method: 'mean', 'median', or 'max'.

    Returns:
        (unique_patient_ids, patient_probs, patient_labels) where
        patient_labels are the majority vote of the image-level labels.
    """
    unique_ids = np.unique(patient_ids)
    patient_probs = np.zeros(len(unique_ids))

    agg_fn = {"mean": np.mean, "median": np.median, "max": np.max}[method]

    for i, pid in enumerate(unique_ids):
        mask = patient_ids == pid
        patient_probs[i] = agg_fn(image_probs[mask])

    return unique_ids, patient_probs
