"""
Patient-level data splitting.

Ensures no data leakage by splitting at the patient level — all images
from the same patient belong to exactly one split.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.config import RANDOM_SEED, SPLITS_DIR


def create_patient_splits(
    manifest_csv: str | Path,
    output_dir: str | Path = SPLITS_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Split a manifest CSV into train / val / test respecting patient groups.

    Args:
        manifest_csv: Path to the full CSV with columns
                      [image_path, label, patient_id].
        output_dir: Where to write train.csv, val.csv, test.csv.
        train_ratio: Fraction of patients for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for test.
        seed: Random seed.

    Returns:
        Dict with keys 'train', 'val', 'test' mapping to DataFrames.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    df = pd.read_csv(manifest_csv)

    # Aggregate to patient level for stratified splitting
    patient_df = (
        df.groupby("patient_id")["label"]
        .max()  # patient is anemic if any image is
        .reset_index()
    )

    # First split: separate test set
    remaining_ratio = 1.0 - test_ratio
    patients_remaining, patients_test = train_test_split(
        patient_df,
        test_size=test_ratio,
        stratify=patient_df["label"],
        random_state=seed,
    )

    # Second split: separate val from training
    val_adjusted = val_ratio / remaining_ratio
    patients_train, patients_val = train_test_split(
        patients_remaining,
        test_size=val_adjusted,
        stratify=patients_remaining["label"],
        random_state=seed,
    )

    # Map patients back to images
    splits: dict[str, pd.DataFrame] = {}
    for name, patient_subset in [
        ("train", patients_train),
        ("val", patients_val),
        ("test", patients_test),
    ]:
        mask = df["patient_id"].isin(patient_subset["patient_id"])
        split_df = df[mask].reset_index(drop=True)
        splits[name] = split_df

    # Save to disk
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in splits.items():
        split_df.to_csv(output_dir / f"{name}.csv", index=False)
        print(
            f"  {name:5s}: {len(split_df):>5d} images, "
            f"{split_df['patient_id'].nunique():>4d} patients, "
            f"anemic={split_df['label'].mean():.1%}"
        )

    return splits


def create_cv_folds(
    manifest_csv: str | Path,
    n_folds: int = 5,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create patient-level stratified group k-fold indices.

    Returns:
        List of (train_indices, val_indices) tuples per fold.
    """
    df = pd.read_csv(manifest_csv)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df, df["label"], groups=df["patient_id"]))
    return folds
