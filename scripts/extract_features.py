#!/usr/bin/env python3
"""
Extract ResNet50 features (CNN embeddings) from nail images.

Usage:
    python scripts/extract_features.py --data-root data/raw --output data/cnn_embeddings.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR, SPLITS_DIR
from src.data.dataset import NailDataset
from src.features.extractor import ResNet50Extractor
from src.preprocessing.transforms import get_val_transforms
from src.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Extract CNN features")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output", type=str, default=str(DATA_DIR / "cnn_embeddings.npz"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    extractor = ResNet50Extractor()
    print(f"Using device: {extractor.device}")
    print(f"Embedding dim: {extractor.embedding_dim}")

    transform = get_val_transforms()
    save_dict = {}

    for split in ["train", "val", "test"]:
        csv_path = SPLITS_DIR / f"{split}.csv"
        if not csv_path.exists():
            print(f"⚠️  {csv_path} not found, skipping")
            continue

        dataset = NailDataset(
            csv_path=csv_path,
            root_dir=args.data_root,
            transform=transform,
        )
        print(f"\n── {split.upper()} ── {dataset}")

        embeddings, labels = extractor.extract_from_dataset(
            dataset, batch_size=args.batch_size
        )
        save_dict[f"{split}_embeddings"] = embeddings
        save_dict[f"{split}_labels"] = labels

        df = pd.read_csv(csv_path)
        save_dict[f"{split}_patient_ids"] = df["patient_id"].values

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **save_dict)
    print(f"\n✅ Saved CNN embeddings → {output_path}")


if __name__ == "__main__":
    main()
