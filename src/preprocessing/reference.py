"""
Reference standards for colour calibration.

Provides functions to compute and store reference statistics from a
representative subset of healthy nail images, which can then be used
by the harmonisation module.
"""

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE


def compute_reference_stats(
    image_paths: list[str | Path],
    max_images: int = 200,
) -> dict[str, np.ndarray]:
    """Compute per-channel mean / std from a set of reference images.

    Args:
        image_paths: Paths to healthy-nail images.
        max_images: Cap the number of images used.

    Returns:
        Dict with keys 'channel_means', 'channel_stds',
        'histogram_r', 'histogram_g', 'histogram_b'.
    """
    rng = np.random.default_rng(42)
    if len(image_paths) > max_images:
        indices = rng.choice(len(image_paths), max_images, replace=False)
        image_paths = [image_paths[i] for i in indices]

    channel_sums = np.zeros(3, dtype=np.float64)
    channel_sq_sums = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    histograms = [np.zeros(256, dtype=np.float64) for _ in range(3)]

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB").resize(IMAGE_SIZE)
        arr = np.array(img, dtype=np.float64)

        n_pixels = arr.shape[0] * arr.shape[1]
        pixel_count += n_pixels

        for c in range(3):
            channel_sums[c] += arr[:, :, c].sum()
            channel_sq_sums[c] += (arr[:, :, c] ** 2).sum()
            hist, _ = np.histogram(arr[:, :, c].ravel(), bins=256, range=(0, 256))
            histograms[c] += hist.astype(np.float64)

    channel_means = channel_sums / pixel_count
    channel_stds = np.sqrt(channel_sq_sums / pixel_count - channel_means ** 2)

    # Normalise histograms to probability distributions
    for c in range(3):
        total = histograms[c].sum()
        if total > 0:
            histograms[c] /= total

    return {
        "channel_means": channel_means,
        "channel_stds": channel_stds,
        "histogram_r": histograms[0],
        "histogram_g": histograms[1],
        "histogram_b": histograms[2],
    }


def save_reference(stats: dict[str, np.ndarray], path: str | Path) -> None:
    """Persist reference statistics to a .npz file."""
    np.savez(str(path), **stats)
    print(f"Saved reference stats → {path}")


def load_reference(path: str | Path) -> dict[str, np.ndarray]:
    """Load reference statistics from a .npz file."""
    data = np.load(str(path))
    return {key: data[key] for key in data.files}
