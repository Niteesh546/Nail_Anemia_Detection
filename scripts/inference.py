#!/usr/bin/env python3
"""
CLI inference for anemia detection from nail images.

Usage:
    python scripts/inference.py --image path/to/nail.jpg
    python scripts/inference.py --image nail.jpg --details
    python scripts/inference.py --image nail.jpg --output results.json
    python scripts/inference.py --image nail.jpg --mode balanced
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CHECKPOINTS_DIR, MODEL_PATH, SCALER_PATH
from src.inference.pipeline import InferencePipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict anemia from a fingernail image"
    )
    parser.add_argument(
        "--image", "-i", type=str, required=True,
        help="Path to nail image",
    )
    parser.add_argument(
        "--model", type=str, default=str(MODEL_PATH),
        help="Path to trained model (.joblib)",
    )
    parser.add_argument(
        "--scaler", type=str, default=str(SCALER_PATH),
        help="Path to feature scaler (.joblib)",
    )
    parser.add_argument(
        "--mode", type=str, default="high_recall",
        choices=["high_recall", "balanced"],
        help="Prediction mode: 'high_recall' (100%% recall) or 'balanced'",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Custom decision threshold (overrides --mode)",
    )
    parser.add_argument(
        "--details", action="store_true",
        help="Show detailed feature values",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Save results to JSON file",
    )
    parser.add_argument(
        "--tta", action="store_true",
        help="Use test-time augmentation for more robust prediction",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)

    # Build pipeline
    pipeline = InferencePipeline(
        model_path=args.model,
        scaler_path=args.scaler,
        threshold=args.threshold,
        mode=args.mode,
    )

    if args.tta:
        # Test-time augmentation
        from PIL import Image
        from src.inference.tta import tta_predict

        image = Image.open(image_path)
        result = tta_predict(pipeline, image, n_augmentations=7)

        print(f"\n{'=' * 50}")
        print(f"  Nail Anemia Detection (TTA)")
        print(f"{'=' * 50}")
        print(f"  Image      : {image_path.name}")
        print(f"  Prediction : {result['prediction'].upper()}")
        print(f"  Probability: {result['mean_prob']:.4f} ± {result['std_prob']:.4f}")
        print(f"  Threshold  : {result['threshold']:.4f}")
        print(f"  Augments   : {result['n_augmentations']}")
        print(f"{'=' * 50}\n")

        if args.output:
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2, default=str)
            print(f"Results saved → {args.output}")
    else:
        # Standard inference
        result = pipeline.predict(image_path, return_features=args.details)

        print(f"\n{'=' * 50}")
        print(f"  Nail Anemia Detection")
        print(f"{'=' * 50}")
        print(f"  Image      : {image_path.name}")
        print(f"  Prediction : {result.prediction.upper()}")
        print(f"  Probability: {result.probability:.4f}")
        print(f"  Threshold  : {result.threshold:.4f}")
        print(f"  Result     : {'⚠️  ANEMIC' if result.is_anemic else '✅ NORMAL'}")
        print(f"\n  {result.recommendation}")
        print(f"{'=' * 50}\n")

        if args.details and result.features:
            print("Feature values:")
            for k, v in result.features.items():
                print(f"  [{k:3d}] = {v:.6f}")

        if args.output:
            with open(args.output, "w") as f:
                f.write(result.to_json())
            print(f"Results saved → {args.output}")


if __name__ == "__main__":
    main()
