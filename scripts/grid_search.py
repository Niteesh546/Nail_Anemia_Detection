#!/usr/bin/env python3
"""
Hyperparameter grid search for ensemble classifiers.

Searches over combinations of model hyperparameters using
patient-level cross-validation.

Usage:
    python scripts/grid_search.py --embeddings data/embeddings.npz
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EMBEDDINGS_PATH, RANDOM_SEED
from src.evaluation.cross_validation import run_cross_validation
from src.training.metrics import compute_metrics
from src.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter grid search")
    parser.add_argument(
        "--embeddings", type=str, default=str(EMBEDDINGS_PATH),
    )
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


# Search grid
PARAM_GRID = {
    "lr_C": [0.01, 0.1, 1.0, 10.0],
    "rf_n_estimators": [100, 200, 300],
    "gb_n_estimators": [100, 200, 300],
    "gb_lr": [0.05, 0.1, 0.2],
    "gb_max_depth": [3, 5, 7],
}


def build_model(lr_C, rf_n, gb_n, gb_lr, gb_depth, seed):
    lr = LogisticRegression(C=lr_C, class_weight="balanced", max_iter=1000, random_state=seed)
    rf = RandomForestClassifier(n_estimators=rf_n, class_weight="balanced", random_state=seed, n_jobs=-1)
    gb = GradientBoostingClassifier(
        n_estimators=gb_n, learning_rate=gb_lr, max_depth=gb_depth, random_state=seed
    )
    return VotingClassifier(estimators=[("lr", lr), ("rf", rf), ("gb", gb)], voting="soft")


def main():
    args = parse_args()
    set_seed(args.seed)

    data = np.load(args.embeddings, allow_pickle=True)
    features = data["train_features"]
    labels = data["train_labels"]
    patient_ids = data["train_patient_ids"]

    results = []

    # Simplified search (full grid would be huge)
    configs = [
        {"lr_C": c, "rf_n": rf, "gb_n": gb, "gb_lr": lr, "gb_depth": d}
        for c in PARAM_GRID["lr_C"][:2]
        for rf in PARAM_GRID["rf_n_estimators"][:2]
        for gb in PARAM_GRID["gb_n_estimators"][:2]
        for lr in PARAM_GRID["gb_lr"][:2]
        for d in PARAM_GRID["gb_max_depth"][:2]
    ]

    print(f"Running grid search with {len(configs)} configurations...\n")

    for i, cfg in enumerate(configs):
        print(f"\n{'=' * 60}")
        print(f"Config {i + 1}/{len(configs)}: {cfg}")
        print(f"{'=' * 60}")

        def model_factory():
            return build_model(
                cfg["lr_C"], cfg["rf_n"], cfg["gb_n"],
                cfg["gb_lr"], cfg["gb_depth"], args.seed
            )

        cv_results = run_cross_validation(
            features, labels, patient_ids,
            model_factory=model_factory,
            n_folds=args.n_folds,
        )

        results.append({
            "config": cfg,
            "mean_auc": cv_results["mean_metrics"]["auc"],
            "mean_recall": cv_results["mean_metrics"]["recall"],
            "mean_f1": cv_results["mean_metrics"]["f1"],
        })

    # Sort by AUC
    results.sort(key=lambda x: x["mean_auc"], reverse=True)

    print(f"\n{'=' * 60}")
    print("Top 5 Configurations by AUC:")
    print(f"{'=' * 60}")
    for i, r in enumerate(results[:5]):
        print(
            f"  {i + 1}. AUC={r['mean_auc']:.4f}  "
            f"Recall={r['mean_recall']:.4f}  "
            f"F1={r['mean_f1']:.4f}  "
            f"Config={r['config']}"
        )


if __name__ == "__main__":
    main()
