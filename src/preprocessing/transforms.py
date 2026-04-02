"""
Data augmentation transforms for nail images.

Provides both torchvision-compatible transforms for training and
minimal transforms for validation/inference.
"""

import random
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

from src.config import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD


def get_train_transforms() -> transforms.Compose:
    """Strong augmentation pipeline for training.

    Includes geometric and colour jitter designed to simulate
    real-world variation in nail photo capture conditions.
    """
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
        ),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
        ),
        transforms.RandomGrayscale(p=0.02),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


def get_val_transforms() -> transforms.Compose:
    """Minimal transforms for validation and test sets."""
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


def get_inference_transforms() -> transforms.Compose:
    """Transforms for single-image inference (no augmentation)."""
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


class NailAugmentation:
    """Custom augmentation designed for nail-bed colour preservation.

    Unlike standard augmentations, this class avoids transforms that
    would destroy the subtle colour signal used for anemia detection.
    """

    def __init__(
        self,
        brightness_range: tuple[float, float] = (0.85, 1.15),
        contrast_range: tuple[float, float] = (0.85, 1.15),
        noise_std: float = 0.01,
        p_flip: float = 0.5,
        p_blur: float = 0.2,
    ) -> None:
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.noise_std = noise_std
        self.p_flip = p_flip
        self.p_blur = p_blur

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.resize(IMAGE_SIZE, Image.LANCZOS)

        # Random horizontal flip
        if random.random() < self.p_flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        # Subtle brightness adjustment
        factor = random.uniform(*self.brightness_range)
        img = ImageEnhance.Brightness(img).enhance(factor)

        # Subtle contrast adjustment
        factor = random.uniform(*self.contrast_range)
        img = ImageEnhance.Contrast(img).enhance(factor)

        # Occasional mild blur (simulates focus variation)
        if random.random() < self.p_blur:
            img = img.filter(ImageFilter.GaussianBlur(radius=0.5))

        # Convert to array and add slight Gaussian noise
        arr = np.array(img, dtype=np.float32) / 255.0
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std, arr.shape).astype(np.float32)
            arr = np.clip(arr + noise, 0, 1)

        return Image.fromarray((arr * 255).astype(np.uint8))
