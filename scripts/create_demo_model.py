#!/usr/bin/env python3
"""
Create a demo model for deployment testing.

Generates a simple trained ensemble classifier using synthetic data
that mimics the real feature distributions. This allows testing the
full deployment pipeline without the actual dataset.

Usage:
    python scripts/create_demo_model.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def create_synthetic_data(n_samples=500, n_features=68, seed=42):
    """Create synthetic training data mimicking nail colour features."""
    rng = np.random.default_rng(seed)

    # Normal nails: higher redness, more pink, higher saturation
    n_normal = n_samples // 2
    normal = rng.normal(loc=0.6, scale=0.15, size=(n_normal, n_features))

    # Anemic nails: paler, less red, lower saturation
    n_anemic = n_samples - n_normal
    anemic = rng.normal(loc=0.4, scale=0.15, size=(n_anemic, n_features))

    X = np.vstack([normal, anemic])
    y = np.concatenate([np.zeros(n_normal), np.ones(n_anemic)])

    # Shuffle
    idx = rng.permutation(len(X))
    return X[idx], y[idx].astype(int)


def main():
    print("Creating demo model for deployment testing...\n")

    # Generate synthetic data
    X, y = create_synthetic_data(n_samples=500, n_features=68)
    print(f"Synthetic data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Fit scaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Build and train ensemble
    ensemble = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)),
            ("gb", GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)),
        ],
        voting="soft",
    )
    ensemble.fit(X_scaled, y)

    # Quick accuracy check
    probs = ensemble.predict_proba(X_scaled)[:, 1]
    preds = (probs >= 0.5).astype(int)
    acc = (preds == y).mean()
    print(f"Training accuracy: {acc:.2%}")

    # Save to BOTH checkpoints/ and deployment/app/
    project_root = Path(__file__).resolve().parent.parent

    for output_dir in [
        project_root / "checkpoints",
        project_root / "deployment" / "app",
    ]:
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "mlp_model.joblib"
        scaler_path = output_dir / "feature_scaler.joblib"

        joblib.dump(ensemble, model_path)
        joblib.dump(scaler, scaler_path)
        print(f"\n✅ Saved → {output_dir}")
        print(f"   model:  {model_path}")
        print(f"   scaler: {scaler_path}")

    print("\n🎉 Demo model ready! You can now deploy to Hugging Face.")
    print("   (Replace with real trained model later for production use)")


if __name__ == "__main__":
    main()
