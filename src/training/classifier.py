"""
Linear and MLP classifiers.

These classifiers sit on top of pre-extracted embeddings (either
ResNet50 features or handcrafted colour features) to predict anemia.
"""

import torch
import torch.nn as nn

from src.config import MLP_DROPOUT, MLP_HIDDEN_SIZES, NUM_FEATURES


class LinearClassifier(nn.Module):
    """Simple linear classifier (logistic regression in neural-net form).

    Args:
        input_dim: Dimensionality of input features.
        num_classes: Number of output classes (default 2).
    """

    def __init__(self, input_dim: int = NUM_FEATURES, num_classes: int = 2) -> None:
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class MLPClassifier(nn.Module):
    """Multi-layer perceptron classifier.

    Architecture:
        Input → [Hidden₁ → BN → ReLU → Dropout] × n → Output

    Args:
        input_dim: Dimensionality of input features.
        hidden_sizes: List of hidden layer widths.
        num_classes: Number of output classes.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        input_dim: int = NUM_FEATURES,
        hidden_sizes: list[int] | None = None,
        num_classes: int = 2,
        dropout: float = MLP_DROPOUT,
    ) -> None:
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = MLP_HIDDEN_SIZES

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h in hidden_sizes:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h

        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities via softmax."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)
