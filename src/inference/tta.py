"""
Test-time augmentation (TTA) for nail images.

Applies multiple augmented versions of an image at inference time and
averages the predictions to obtain a more robust probability estimate.
"""

from typing import Optional

import numpy as np
from PIL import Image, ImageEnhance

from src.config import IMAGE_SIZE


class TestTimeAugmentor:
    """Generate augmented copies of an image for TTA.

    Strategy:
    - Original image
    - Horizontal flip
    - Slight brightness adjustments (±10 %)
    - Slight contrast adjustments (±10 %)
    - Small rotation (±5 ° )

    All augmentations are deliberately mild to avoid destroying the
    colour signal used for anemia detection.

    Args:
        n_augmentations: Number of augmented versions (excluding original).
    """

    def __init__(self, n_augmentations: int = 5) -> None:
        self.n_augmentations = n_augmentations

    def augment(self, image: Image.Image) -> list[Image.Image]:
        """Return a list of augmented versions of the input image.

        The first element is always the original (resized) image.

        Returns:
            List of PIL Images, length = 1 + n_augmentations.
        """
        img = image.convert("RGB").resize(IMAGE_SIZE, Image.LANCZOS)
        augmented = [img]

        # Horizontal flip
        augmented.append(img.transpose(Image.FLIP_LEFT_RIGHT))

        # Brightness variations
        for factor in [0.9, 1.1]:
            augmented.append(ImageEnhance.Brightness(img).enhance(factor))

        # Contrast variations
        for factor in [0.9, 1.1]:
            augmented.append(ImageEnhance.Contrast(img).enhance(factor))

        # Small rotations
        for angle in [-5, 5]:
            augmented.append(img.rotate(angle, fillcolor=(0, 0, 0)))

        # Trim to requested count + original
        return augmented[: 1 + self.n_augmentations]


def tta_predict(
    pipeline,
    image: Image.Image,
    n_augmentations: int = 5,
) -> dict:
    """Run TTA on a single image and return aggregated results.

    Args:
        pipeline: An InferencePipeline instance.
        image: Input PIL Image.
        n_augmentations: Number of augmented copies.

    Returns:
        Dict with 'mean_prob', 'std_prob', 'prediction', 'individual_probs'.
    """
    tta = TestTimeAugmentor(n_augmentations=n_augmentations)
    images = tta.augment(image)

    probs = []
    for aug_img in images:
        result = pipeline.predict(aug_img)
        probs.append(result.probability)

    probs_arr = np.array(probs)
    mean_prob = float(probs_arr.mean())
    std_prob = float(probs_arr.std())

    is_anemic = mean_prob >= pipeline.threshold
    prediction = "anemia" if is_anemic else "normal"

    return {
        "mean_prob": mean_prob,
        "std_prob": std_prob,
        "prediction": prediction,
        "is_anemic": is_anemic,
        "threshold": pipeline.threshold,
        "individual_probs": probs,
        "n_augmentations": len(images),
    }
