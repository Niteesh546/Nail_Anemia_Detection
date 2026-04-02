"""
Loss functions for anemia detection.

Standard cross-entropy underperforms for medical screening because
we need very high recall.  This module provides alternatives:

- WeightedBCE: class-weight adjusted binary cross-entropy
- FocalLoss: down-weights easy examples to focus on hard ones
- RecallFocusedLoss: custom loss that penalises false negatives heavily
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCELoss(nn.Module):
    """Binary cross-entropy with a positive-class weight.

    Args:
        pos_weight: Multiplier for the anemia (positive) class.
    """

    def __init__(self, pos_weight: float = 5.0) -> None:
        super().__init__()
        self.register_buffer(
            "pos_weight", torch.tensor([pos_weight], dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (N, 2) raw model output.
            targets: (N,) long labels.
        """
        probs = torch.softmax(logits, dim=1)[:, 1]
        targets_float = targets.float()
        loss = F.binary_cross_entropy(
            probs, targets_float, reduction="none"
        )
        weights = torch.where(targets_float == 1, self.pos_weight, torch.ones_like(loss))
        return (loss * weights).mean()


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017) adapted for two-class output.

    Reduces the contribution of well-classified examples so that training
    focuses on borderline cases.

    Args:
        alpha: Weighting factor for the positive class.
        gamma: Focusing parameter (higher = more focus on hard examples).
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        targets_onehot = F.one_hot(targets, num_classes=2).float()

        # Per-class focal weights
        pt = (probs * targets_onehot).sum(dim=1)  # probability of true class
        focal_weight = (1. - pt) ** self.gamma

        # Class-level alpha weighting (higher for positive class)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        loss = alpha_t * focal_weight * ce_loss
        return loss.mean()


class RecallFocusedLoss(nn.Module):
    """Custom loss that adds a recall-penalty term.

    Loss = CE + λ · (1 - recall_proxy)

    The recall proxy is a soft, differentiable approximation of recall
    computed over the mini-batch.

    Args:
        ce_weight: Weight for the standard cross-entropy term.
        recall_weight: Weight for the recall penalty.
        pos_weight: Class weight for the CE term.
    """

    def __init__(
        self,
        ce_weight: float = 1.0,
        recall_weight: float = 5.0,
        pos_weight: float = 3.0,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.recall_weight = recall_weight
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Weighted CE
        weight = torch.tensor(
            [1.0, self.pos_weight], device=logits.device, dtype=torch.float32
        )
        ce_loss = F.cross_entropy(logits, targets, weight=weight)

        # Soft recall proxy
        probs = torch.softmax(logits, dim=1)[:, 1]
        targets_float = targets.float()

        # soft true positives / all positives
        tp = (probs * targets_float).sum()
        fn = ((1 - probs) * targets_float).sum()
        soft_recall = tp / (tp + fn + 1e-8)

        recall_penalty = 1.0 - soft_recall

        return self.ce_weight * ce_loss + self.recall_weight * recall_penalty


def get_loss(
    loss_name: str = "focal",
    pos_weight: float = 5.0,
    **kwargs,
) -> nn.Module:
    """Factory function for loss selection.

    Args:
        loss_name: One of 'ce', 'weighted_bce', 'focal', 'recall'.
        pos_weight: Positive class weight (used by supported losses).

    Returns:
        Instantiated loss module.
    """
    loss_name = loss_name.lower()
    if loss_name == "ce":
        weight = torch.tensor([1.0, pos_weight])
        return nn.CrossEntropyLoss(weight=weight)
    elif loss_name == "weighted_bce":
        return WeightedBCELoss(pos_weight=pos_weight)
    elif loss_name == "focal":
        return FocalLoss(**kwargs)
    elif loss_name == "recall":
        return RecallFocusedLoss(pos_weight=pos_weight, **kwargs)
    else:
        raise ValueError(f"Unknown loss: {loss_name}")
