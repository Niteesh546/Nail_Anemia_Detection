#!/usr/bin/env python3
"""
Train a classifier on pre-computed nail-image features.

Usage:
    python scripts/train_model.py --embeddings data/embeddings.npz
    python scripts/train_model.py --embeddings data/embeddings.npz --loss focal --pos-weight 10.0
    python scripts/train_model.py --embeddings data/embeddings.npz --output-dir checkpoints/exp1
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CHECKPOINTS_DIR,
    DEFAULT_EPOCHS,
    DEFAULT_PATIENCE,
    EMBEDDINGS_PATH,
    RANDOM_SEED,
    THRESHOLD_BALANCED,
    THRESHOLD_HIGH_RECALL,
)
from src.training.ensemble import build_ensemble
from src.training.metrics import (
    compute_metrics,
    find_threshold_for_recall,
    print_metrics,
)
from src.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train anemia classifier")
    parser.add_argument(
        "--embeddings", type=str, default=str(EMBEDDINGS_PATH),
        help="Path to embeddings .npz file",
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(CHECKPOINTS_DIR),
        help="Directory to save model and scaler",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument(
        "--loss", type=str, default="focal",
        choices=["ce", "weighted_bce", "focal", "recall"],
    )
    parser.add_argument("--pos-weight", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--model-type", type=str, default="ensemble",
        choices=["ensemble", "mlp"],
        help="Type of model to train",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────
    print(f"Loading embeddings from {args.embeddings}")
    data = np.load(args.embeddings, allow_pickle=True)
    X_train = data["train_features"]
    y_train = data["train_labels"]
    X_val = data["val_features"]
    y_val = data["val_labels"]

    # Check for test data
    has_test = "test_features" in data
    if has_test:
        X_test = data["test_features"]
        y_test = data["test_labels"]

    print(f"Train: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Val:   {X_val.shape[0]} samples")
    if has_test:
        print(f"Test:  {X_test.shape[0]} samples")

    # ── Scale features ────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # ── Train model ───────────────────────────────
    if args.model_type == "ensemble":
        print("\nTraining ensemble classifier...")
        model = build_ensemble(seed=args.seed)
        model.fit(X_train_scaled, y_train)
    else:
        # MLP via sklearn for simplicity in this script
        from sklearn.neural_network import MLPClassifier
        print("\nTraining MLP classifier...")
        model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=args.epochs,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=args.seed,
        )
        model.fit(X_train_scaled, y_train)

    # ── Evaluate on validation set ────────────────
    val_probs = model.predict_proba(X_val_scaled)[:, 1]

    # Standard threshold
    val_metrics = compute_metrics(y_val, val_probs, threshold=0.5)
    print_metrics(val_metrics, title="Validation (threshold=0.5)")

    # Find threshold for 100% recall
    threshold_hr, metrics_hr = find_threshold_for_recall(
        y_val, val_probs, target_recall=1.0
    )
    print_metrics(metrics_hr, title=f"Validation (100% recall, threshold={threshold_hr:.3f})")

    # ── Evaluate on test set ──────────────────────
    if has_test:
        X_test_scaled = scaler.transform(X_test)
        test_probs = model.predict_proba(X_test_scaled)[:, 1]

        test_metrics = compute_metrics(y_test, test_probs, threshold=threshold_hr)
        print_metrics(test_metrics, title="Test set")

    # ── Save ──────────────────────────────────────
    model_path = output_dir / "mlp_model.joblib"
    scaler_path = output_dir / "feature_scaler.joblib"
    threshold_path = output_dir / "optimal_threshold.txt"

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    with open(threshold_path, "w") as f:
        f.write(str(threshold_hr))

    print(f"\n✅ Model saved    → {model_path}")
    print(f"✅ Scaler saved   → {scaler_path}")
    print(f"✅ Threshold saved → {threshold_path}  (value={threshold_hr:.4f})")


if __name__ == "__main__":
    main()
