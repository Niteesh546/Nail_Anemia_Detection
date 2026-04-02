#!/usr/bin/env python3
"""
Feature engineering — extract 68+ handcrafted colour features from nail images.

Reads train/val/test CSVs, extracts features for every image, and saves
the feature matrix to data/embeddings.npz.

Usage:
    python scripts/feature_engineering.py
    python scripts/feature_engineering.py --data-root /path/to/images
    python scripts/feature_engineering.py --output data/embeddings.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    EMBEDDINGS_PATH,
    SPLITS_DIR,
    TRAIN_CSV,
    VAL_CSV,
    TEST_CSV,
)
from src.inference.pipeline import extract_handcrafted_features


def parse_args():
    parser = argparse.ArgumentParser(description="Extract handcrafted features")
    parser.add_argument(
        "--data-root", type=str, default=None,
        help="Root directory containing the nail images",
    )
    parser.add_argument(
        "--output", type=str, default=str(EMBEDDINGS_PATH),
        help="Output .npz path",
    )
    parser.add_argument(
        "--splits-dir", type=str, default=str(SPLITS_DIR),
        help="Directory containing train/val/test CSVs",
    )
    return parser.parse_args()


def extract_features_from_csv(
    csv_path: Path,
    data_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract features for all images in a CSV manifest.

    Returns:
        (features, labels, patient_ids)
    """
    df = pd.read_csv(csv_path)
    features_list = []
    labels = df["label"].values
    patient_ids = df["patient_id"].values

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {csv_path.name}"):
        img_path = Path(row["image_path"])
        if data_root:
            img_path = data_root / img_path

        try:
            img = Image.open(img_path).convert("RGB")
            feats = extract_handcrafted_features(img)
            features_list.append(feats)
        except Exception as e:
            print(f"  ⚠️  Error processing {img_path}: {e}")
            # Use zeros as fallback
            features_list.append(np.zeros(68, dtype=np.float64))

    features = np.stack(features_list, axis=0)
    return features, labels, patient_ids


def main():
    args = parse_args()
    splits_dir = Path(args.splits_dir)
    data_root = Path(args.data_root) if args.data_root else None
    output_path = Path(args.output)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {}

    for split_name, csv_name in [("train", "train.csv"), ("val", "val.csv"), ("test", "test.csv")]:
        csv_path = splits_dir / csv_name
        if not csv_path.exists():
            print(f"⚠️  {csv_path} not found, skipping")
            continue

        print(f"\n── {split_name.upper()} ──")
        features, labels, patient_ids = extract_features_from_csv(csv_path, data_root)

        save_dict[f"{split_name}_features"] = features
        save_dict[f"{split_name}_labels"] = labels
        save_dict[f"{split_name}_patient_ids"] = patient_ids
        print(f"  → {features.shape[0]} images, {features.shape[1]} features")

    np.savez_compressed(output_path, **save_dict)
    print(f"\n✅ Saved features → {output_path}")


if __name__ == "__main__":
    main()
