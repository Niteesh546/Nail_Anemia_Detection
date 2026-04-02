"""
NailDataset — PyTorch Dataset for fingernail images.

Supports loading from a CSV manifest (image_path, label, patient_id),
optional transforms, and on-the-fly feature extraction.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config import IMAGE_SIZE, LABEL_NAMES


class NailDataset(Dataset):
    """PyTorch Dataset that loads nail images and labels from a CSV file.

    Expected CSV columns:
        image_path  — relative or absolute path to the image file
        label       — 0 (normal) or 1 (anemic)
        patient_id  — unique patient identifier

    Args:
        csv_path: Path to the CSV manifest.
        root_dir: Optional root directory prepended to image_path.
        transform: Optional torchvision-style transform applied to each image.
        return_path: If True, __getitem__ also returns the image path.
    """

    def __init__(
        self,
        csv_path: str | Path,
        root_dir: Optional[str | Path] = None,
        transform: Optional[Callable] = None,
        return_path: bool = False,
    ) -> None:
        self.df = pd.read_csv(csv_path)
        self.root_dir = Path(root_dir) if root_dir else None
        self.transform = transform
        self.return_path = return_path

        # Validate required columns
        required = {"image_path", "label", "patient_id"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

    # ─── Properties ────────────────────────────────────────
    @property
    def labels(self) -> np.ndarray:
        """Return all labels as a numpy array."""
        return self.df["label"].values

    @property
    def patient_ids(self) -> np.ndarray:
        """Return all patient IDs as a numpy array."""
        return self.df["patient_id"].values

    @property
    def class_counts(self) -> dict[int, int]:
        """Return {label: count} mapping."""
        return dict(self.df["label"].value_counts())

    @property
    def class_weights(self) -> torch.Tensor:
        """Return inverse-frequency class weights for loss balancing."""
        counts = self.class_counts
        total = sum(counts.values())
        weights = [total / (len(counts) * counts[c]) for c in sorted(counts)]
        return torch.tensor(weights, dtype=torch.float32)

    # ─── Dataset interface ─────────────────────────────────
    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = Path(row["image_path"])
        if self.root_dir:
            img_path = self.root_dir / img_path

        image = Image.open(img_path).convert("RGB")
        image = image.resize(IMAGE_SIZE, Image.LANCZOS)

        if self.transform:
            image = self.transform(image)
        else:
            image = torch.tensor(
                np.array(image).transpose(2, 0, 1), dtype=torch.float32
            ) / 255.0

        label = torch.tensor(row["label"], dtype=torch.long)

        if self.return_path:
            return image, label, str(img_path)
        return image, label

    # ─── Helpers ───────────────────────────────────────────
    def get_patient_indices(self, patient_id: str) -> list[int]:
        """Return row indices for a specific patient."""
        mask = self.df["patient_id"] == patient_id
        return self.df.index[mask].tolist()

    def label_name(self, label: int) -> str:
        """Human-readable label name."""
        return LABEL_NAMES.get(label, f"unknown({label})")

    def summary(self) -> str:
        """Pretty-print dataset statistics."""
        n_patients = self.df["patient_id"].nunique()
        counts = self.class_counts
        lines = [
            f"NailDataset: {len(self)} images, {n_patients} patients",
            f"  Normal : {counts.get(0, 0)}",
            f"  Anemic : {counts.get(1, 0)}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()
