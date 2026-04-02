#!/usr/bin/env python3
"""
Data preparation — build the image manifest and create train/val/test splits.

Expects a directory structure like:
    data/raw/anemic/img001.jpg
    data/raw/normal/img002.jpg

Usage:
    python scripts/prepare_data.py --data-dir data/raw
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR, RANDOM_SEED, SPLITS_DIR
from src.data.splits import create_patient_splits


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare data splits")
    parser.add_argument(
        "--data-dir", type=str, required=True,
        help="Root directory with anemic/ and normal/ subfolders",
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(SPLITS_DIR),
        help="Output directory for CSV splits",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def build_manifest(data_dir: Path) -> pd.DataFrame:
    """Scan image directory and build a manifest DataFrame.

    Attempts to infer patient_id from the filename pattern.
    Common patterns:
        P001_01.jpg  → patient P001, image 01
        anemic_123_1.jpg → patient 123
    """
    records = []
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for label_name, label_val in [("anemic", 1), ("normal", 0)]:
        label_dir = data_dir / label_name
        if not label_dir.exists():
            # Try alternative names
            for alt in [label_name.capitalize(), label_name.upper()]:
                alt_dir = data_dir / alt
                if alt_dir.exists():
                    label_dir = alt_dir
                    break

        if not label_dir.exists():
            print(f"⚠️  Directory not found: {label_dir}")
            continue

        for img_path in sorted(label_dir.iterdir()):
            if img_path.suffix.lower() not in image_exts:
                continue

            # Infer patient ID from filename
            stem = img_path.stem
            parts = stem.replace("-", "_").split("_")

            # Heuristic: first numeric-ish part is patient ID
            patient_id = parts[0]
            for p in parts:
                if p.isdigit():
                    patient_id = p
                    break

            records.append({
                "image_path": str(img_path.relative_to(data_dir.parent)),
                "label": label_val,
                "patient_id": f"{label_name}_{patient_id}",
            })

    df = pd.DataFrame(records)
    print(f"Found {len(df)} images ({df['patient_id'].nunique()} patients)")
    print(f"  Anemic : {(df['label'] == 1).sum()}")
    print(f"  Normal : {(df['label'] == 0).sum()}")
    return df


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)

    # Build manifest
    manifest = build_manifest(data_dir)

    # Save full manifest
    manifest_path = DATA_DIR / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    print(f"Saved manifest → {manifest_path}")

    # Create splits
    print("\nCreating patient-level splits...")
    create_patient_splits(
        manifest_csv=manifest_path,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print("\n✅ Data preparation complete!")


if __name__ == "__main__":
    main()
