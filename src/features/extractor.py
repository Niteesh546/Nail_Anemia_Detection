"""
ResNet50 feature extractor.

Extracts 2048-d embedding vectors from nail images using a pretrained
ResNet50 with the classification head removed.  These embeddings are
saved to disk so that downstream classifiers can train without the CNN
in the loop.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from src.config import IMAGE_SIZE
from src.preprocessing.transforms import get_val_transforms
from src.utils.seed import get_device


class ResNet50Extractor(nn.Module):
    """Frozen ResNet50 backbone that outputs 2048-d embeddings."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        super().__init__()
        self.device = device or get_device()

        weights = models.ResNet50_Weights.IMAGENET1K_V2
        backbone = models.resnet50(weights=weights)

        # Remove the final FC layer → output is (batch, 2048)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.features.eval()
        self.features.to(self.device)

        # Freeze all parameters
        for param in self.features.parameters():
            param.requires_grad = False

        self.embedding_dim = 2048

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        out = self.features(x)
        return out.squeeze(-1).squeeze(-1)

    @torch.no_grad()
    def extract_from_dataset(
        self,
        dataset,
        batch_size: int = 32,
        num_workers: int = 4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract embeddings for an entire dataset.

        Args:
            dataset: A PyTorch Dataset returning (image, label).
            batch_size: Batch size for the DataLoader.
            num_workers: Number of data-loading workers.

        Returns:
            (embeddings, labels) as numpy arrays.
        """
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        all_embeddings = []
        all_labels = []

        for images, labels in tqdm(loader, desc="Extracting features"):
            embs = self.forward(images)
            all_embeddings.append(embs.cpu().numpy())
            all_labels.append(labels.numpy())

        embeddings = np.concatenate(all_embeddings, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        return embeddings, labels

    @torch.no_grad()
    def extract_single(self, image: Image.Image) -> np.ndarray:
        """Extract embedding for a single PIL image.

        Returns:
            1-D numpy array of shape (2048,).
        """
        transform = get_val_transforms()
        tensor = transform(image).unsqueeze(0)
        emb = self.forward(tensor)
        return emb.cpu().numpy().squeeze(0)
