"""Compatibility helpers for the historical experiment scripts.

The active implementation is in ``src.evaluation``. This module remains so
older notebooks can import the previous metric names without duplicating logic.
"""

import torch
from torch import nn

from src.evaluation import evaluate_segmentation


def calculation_metric(prediction: torch.Tensor, masks: torch.Tensor) -> dict[str, float]:
    metrics = evaluate_segmentation(prediction, masks)
    return {
        "IoU": metrics["iou"],
        "Dice": metrics["dice"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
    }


class DiceLoss(nn.Module):
    """Differentiable Dice loss retained for future training work."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits, dim=1)[:, 1]
        target = target.float()
        intersection = (probabilities * target).sum(dim=(1, 2))
        total = probabilities.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
        dice = (2 * intersection + self.smooth) / (total + self.smooth)
        return 1 - dice.mean()
