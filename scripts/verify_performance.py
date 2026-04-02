#!/usr/bin/env python3
"""
Verify model performance on the test set.

Loads the saved model, scaler, and threshold, then runs evaluation
on the held-out test set to confirm reported metrics.

Usage:
    python scripts/verify_performance.py
    python scripts/verify_performance.py --embeddings data/embeddings.npz
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CHECKPOINTS_DIR,
    EMBEDDINGS_PATH,
    MODEL_PATH,
    SCALER_PATH,
    THRESHOLD_PATH,
)
from src.training.ensemble import aggregate_patient_predictions
from src.training.metrics import (
    classification_summary,
    compute_metrics,
    print_metrics,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Verify model performance")
    parser.add_argument("--embeddings", type=str, default=str(EMBEDDINGS_PATH))
    parser.add_argument("--model", type=str, default=str(MODEL_PATH))
    parser.add_argument("--scaler", type=str, default=str(SCALER_PATH))
    parser.add_argument("--threshold-file", type=str, default=str(THRESHOLD_PATH))
    return parser.parse_args()


def main():
    args = parse_args()

    # Load model, scaler, threshold
    print("Loading model artifacts...")
    model = joblib.load(args.model)
    scaler = joblib.load(args.scaler)

    threshold = 0.255  # default
    threshold_path = Path(args.threshold_file)
    if threshold_path.exists():
        threshold = float(threshold_path.read_text().strip())
    print(f"Threshold: {threshold:.4f}")

    # Load test data
    data = np.load(args.embeddings, allow_pickle=True)
    if "test_features" not in data:
        print("❌ No test features found in embeddings file")
        sys.exit(1)

    X_test = data["test_features"]
    y_test = data["test_labels"]
    patient_ids = data.get("test_patient_ids", None)

    X_test_scaled = scaler.transform(X_test)

    # Predict
    probs = model.predict_proba(X_test_scaled)[:, 1]

    # Image-level metrics
    print("\n" + "=" * 60)
    img_metrics = compute_metrics(y_test, probs, threshold=threshold)
    print_metrics(img_metrics, title="Image-level Test Metrics")
    print("\n" + classification_summary(y_test, probs, threshold=threshold))

    # Patient-level metrics (if patient IDs available)
    if patient_ids is not None:
        print("=" * 60)
        unique_ids, patient_probs = aggregate_patient_predictions(
            probs, patient_ids, method="mean"
        )

        # Get patient-level labels
        patient_labels = np.array([
            int(y_test[patient_ids == pid].max())
            for pid in unique_ids
        ])

        patient_metrics = compute_metrics(patient_labels, patient_probs, threshold=threshold)
        print_metrics(patient_metrics, title="Patient-level Test Metrics")

    print("\n✅ Verification complete!")


if __name__ == "__main__":
    main()
