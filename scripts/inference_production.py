#!/usr/bin/env python3
"""
Production inference script — batch processing with structured output.

Processes an entire directory or list of images and exports results as
CSV or JSON, suitable for clinical integration.

Usage:
    python scripts/inference_production.py --input-dir /path/to/images --output results.csv
    python scripts/inference_production.py --image-list files.txt --output results.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODEL_PATH, SCALER_PATH
from src.inference.pipeline import InferencePipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Production batch inference")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-dir", type=str, help="Directory of images")
    group.add_argument("--image-list", type=str, help="Text file with image paths")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output file (.csv or .json)")
    parser.add_argument("--model", type=str, default=str(MODEL_PATH))
    parser.add_argument("--scaler", type=str, default=str(SCALER_PATH))
    parser.add_argument("--mode", type=str, default="high_recall", choices=["high_recall", "balanced"])
    parser.add_argument("--threshold", type=float, default=None)
    return parser.parse_args()


def collect_images(args) -> list[Path]:
    """Collect image paths from directory or text file."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    if args.input_dir:
        input_dir = Path(args.input_dir)
        images = sorted(
            p for p in input_dir.rglob("*")
            if p.suffix.lower() in image_exts
        )
    else:
        with open(args.image_list) as f:
            images = [Path(line.strip()) for line in f if line.strip()]

    return images


def main():
    args = parse_args()

    images = collect_images(args)
    if not images:
        print("❌ No images found")
        sys.exit(1)

    print(f"Found {len(images)} images")

    pipeline = InferencePipeline(
        model_path=args.model,
        scaler_path=args.scaler,
        threshold=args.threshold,
        mode=args.mode,
    )

    results = []
    for i, img_path in enumerate(images):
        print(f"  [{i + 1}/{len(images)}] {img_path.name}", end=" ")
        try:
            result = pipeline.predict(img_path)
            results.append({
                "image": str(img_path),
                "prediction": result.prediction,
                "probability": round(result.probability, 4),
                "is_anemic": result.is_anemic,
                "threshold": result.threshold,
                "recommendation": result.recommendation,
            })
            icon = "⚠️" if result.is_anemic else "✅"
            print(f"→ {icon} {result.prediction} ({result.probability:.3f})")
        except Exception as e:
            print(f"→ ❌ Error: {e}")
            results.append({
                "image": str(img_path),
                "prediction": "error",
                "probability": None,
                "is_anemic": None,
                "threshold": None,
                "recommendation": str(e),
            })

    # Save results
    output_path = Path(args.output)
    if output_path.suffix == ".json":
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
    else:
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Summary
    n_anemic = sum(1 for r in results if r["is_anemic"])
    n_normal = sum(1 for r in results if r["is_anemic"] is False)
    n_error = sum(1 for r in results if r["is_anemic"] is None)

    print(f"\n{'=' * 50}")
    print(f"  Results: {n_anemic} anemic, {n_normal} normal, {n_error} errors")
    print(f"  Saved → {output_path}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
