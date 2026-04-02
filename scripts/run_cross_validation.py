#!/usr/bin/env python3
"""
Run patient-level cross-validation.

Usage:
    python scripts/run_cross_validation.py
    python scripts/run_cross_validation.py --embeddings data/embeddings.npz --n-folds 5
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EMBEDDINGS_PATH, N_CV_FOLDS, RANDOM_SEED
from src.evaluation.cross_validation import run_cross_validation
from src.evaluation.threshold import optimize_threshold_recall, optimize_threshold_f1
from src.training.ensemble import build_ensemble
from src.training.metrics import print_metrics
from src.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Run cross-validation")
    parser.add_argument("--embeddings", type=str, default=str(EMBEDDINGS_PATH))
    parser.add_argument("--n-folds", type=int, default=N_CV_FOLDS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    print("Loading features...")
    data = np.load(args.embeddings, allow_pickle=True)
    features = data["train_features"]
    labels = data["train_labels"]
    patient_ids = data["train_patient_ids"]

    print(f"Samples: {len(labels)} | Features: {features.shape[1]}")
    print(f"Class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")

    # Run CV
    cv_results = run_cross_validation(
        features=features,
        labels=labels,
        patient_ids=patient_ids,
        model_factory=lambda: build_ensemble(seed=args.seed),
        n_folds=args.n_folds,
        seed=args.seed,
    )

    # Threshold optimisation on OOF predictions
    oof_probs = cv_results["oof_probs"]
    oof_labels = cv_results["oof_labels"]

    print("\n── Threshold Optimisation (on OOF predictions) ──")

    # 100% recall threshold
    t_recall, m_recall = optimize_threshold_recall(oof_labels, oof_probs, target_recall=1.0)
    print(f"\n100% Recall threshold: {t_recall:.4f}")
    print_metrics(m_recall, title="100% Recall Mode")

    # F1-optimal threshold
    t_f1, m_f1 = optimize_threshold_f1(oof_labels, oof_probs)
    print(f"\nF1-optimal threshold: {t_f1:.4f}")
    print_metrics(m_f1, title="Balanced Mode (F1-optimal)")

    print("\n✅ Cross-validation complete!")


if __name__ == "__main__":
    main()
