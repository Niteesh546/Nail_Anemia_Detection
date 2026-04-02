"""
Training loop for PyTorch classifiers.

Supports weighted losses, early stopping, learning-rate scheduling,
and patient-level metric aggregation during validation.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_PATIENCE,
    MLP_LEARNING_RATE,
    MLP_WEIGHT_DECAY,
)
from src.training.metrics import compute_metrics
from src.utils.seed import get_device


class Trainer:
    """Handles the full training lifecycle for a PyTorch classifier.

    Args:
        model: The nn.Module to train.
        criterion: Loss function.
        optimizer: Optimizer (constructed externally for flexibility).
        device: Device to train on.
        patience: Early-stopping patience (epochs without val improvement).
        checkpoint_dir: Where to save the best model.
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        device: torch.device | None = None,
        patience: int = DEFAULT_PATIENCE,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)

        self.optimizer = optimizer or torch.optim.Adam(
            model.parameters(),
            lr=MLP_LEARNING_RATE,
            weight_decay=MLP_WEIGHT_DECAY,
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode="max", patience=5, factor=0.5
        )

        self.patience = patience
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

        # Tracking
        self.best_val_auc = 0.0
        self.epochs_without_improvement = 0
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_auc": [],
            "val_recall": [],
        }

    def fit(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_features: np.ndarray,
        val_labels: np.ndarray,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> dict[str, list[float]]:
        """Train the model on pre-extracted features.

        Args:
            train_features: (N_train, D) array.
            train_labels: (N_train,) array.
            val_features: (N_val, D) array.
            val_labels: (N_val,) array.
            epochs: Maximum training epochs.
            batch_size: Mini-batch size.

        Returns:
            Training history dict.
        """
        train_loader = self._make_loader(train_features, train_labels, batch_size, shuffle=True)
        val_loader = self._make_loader(val_features, val_labels, batch_size, shuffle=False)

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_loss, val_metrics = self._validate(val_loader)

            val_auc = val_metrics.get("auc", 0.0)
            self.scheduler.step(val_auc)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_auc"].append(val_auc)
            self.history["val_recall"].append(val_metrics.get("recall", 0.0))

            lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:3d}/{epochs} │ "
                f"train_loss={train_loss:.4f} │ "
                f"val_loss={val_loss:.4f} │ "
                f"val_auc={val_auc:.4f} │ "
                f"val_recall={val_metrics.get('recall', 0):.3f} │ "
                f"lr={lr:.1e}"
            )

            # Early stopping
            if val_auc > self.best_val_auc:
                self.best_val_auc = val_auc
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch)
            else:
                self.epochs_without_improvement += 1
                if self.epochs_without_improvement >= self.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        return self.history

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for features, labels in loader:
            features = features.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(features)
            loss = self.criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> tuple[float, dict]:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        all_probs = []
        all_labels = []

        for features, labels in loader:
            features = features.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(features)
            loss = self.criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)[:, 1]

            total_loss += loss.item()
            n_batches += 1
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        avg_loss = total_loss / max(n_batches, 1)
        all_probs = np.concatenate(all_probs)
        all_labels = np.concatenate(all_labels)

        metrics = compute_metrics(all_labels, all_probs)
        return avg_loss, metrics

    def _save_checkpoint(self, epoch: int) -> None:
        if self.checkpoint_dir is None:
            return
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / "best_model.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_val_auc": self.best_val_auc,
            },
            path,
        )

    def _make_loader(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffle: bool,
    ) -> DataLoader:
        X = torch.tensor(features, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        dataset = TensorDataset(X, y)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
