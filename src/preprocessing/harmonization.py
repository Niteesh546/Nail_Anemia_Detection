"""
Colour harmonisation across nail images.

Different capture devices and lighting conditions introduce colour shifts
that confound anemia detection.  This module provides methods to reduce
that variation without destroying the medically-relevant colour signal.
"""

from typing import Optional

import cv2
import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE


def histogram_match_channel(
    source: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Match the histogram of *source* to *reference* for a single channel.

    Args:
        source: 2-D uint8 array (H, W).
        reference: 2-D uint8 array (H, W).

    Returns:
        Matched 2-D uint8 array.
    """
    src_hist, _ = np.histogram(source.ravel(), bins=256, range=(0, 256))
    ref_hist, _ = np.histogram(reference.ravel(), bins=256, range=(0, 256))

    src_cdf = src_hist.cumsum().astype(np.float64)
    src_cdf /= src_cdf[-1]

    ref_cdf = ref_hist.cumsum().astype(np.float64)
    ref_cdf /= ref_cdf[-1]

    # Build look-up table
    lut = np.zeros(256, dtype=np.uint8)
    for src_val in range(256):
        closest = np.argmin(np.abs(ref_cdf - src_cdf[src_val]))
        lut[src_val] = closest

    return lut[source]


def harmonize_colors(
    image: np.ndarray | Image.Image,
    reference: np.ndarray | Image.Image,
    strength: float = 0.5,
) -> np.ndarray:
    """Harmonise *image* colours toward a *reference* image.

    Uses per-channel histogram matching blended with the original at
    the given *strength* (0 = no change, 1 = full matching).

    Args:
        image: Input image (H, W, 3) uint8 or PIL Image.
        reference: Reference image to match against.
        strength: Blending factor in [0, 1].

    Returns:
        Harmonised image as uint8 ndarray (H, W, 3).
    """
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
    if isinstance(reference, Image.Image):
        reference = np.array(reference.convert("RGB"))

    # Resize reference to match source
    if image.shape[:2] != reference.shape[:2]:
        reference = cv2.resize(reference, (image.shape[1], image.shape[0]))

    matched = np.zeros_like(image)
    for c in range(3):
        matched[:, :, c] = histogram_match_channel(image[:, :, c], reference[:, :, c])

    # Blend
    result = (strength * matched + (1 - strength) * image).astype(np.uint8)
    return result


def standardize_lighting(
    image: np.ndarray | Image.Image,
    target_brightness: float = 140.0,
) -> np.ndarray:
    """Adjust image brightness to a target mean without altering colour ratios.

    This shifts the overall luminance while preserving the relative
    R/G/B ratios that carry the anemia signal.

    Args:
        image: Input image.
        target_brightness: Desired mean brightness (0-255).

    Returns:
        Adjusted image as uint8 ndarray.
    """
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))

    current_brightness = image.mean()
    if current_brightness == 0:
        return image

    ratio = target_brightness / current_brightness
    adjusted = np.clip(image.astype(np.float32) * ratio, 0, 255).astype(np.uint8)
    return adjusted


def white_balance(image: np.ndarray | Image.Image) -> np.ndarray:
    """Simple grey-world white balance.

    Assumes the average colour of the scene should be neutral grey —
    a reasonable approximation for close-up nail photographs.
    """
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))

    result = image.astype(np.float32)
    avg = result.mean(axis=(0, 1))
    global_avg = avg.mean()

    for c in range(3):
        if avg[c] > 0:
            result[:, :, c] *= global_avg / avg[c]

    return np.clip(result, 0, 255).astype(np.uint8)
