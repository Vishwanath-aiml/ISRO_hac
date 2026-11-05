"""Binary segmentation metrics kept independent from training."""

from typing import Mapping
import torch


def _as_batch(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if value.ndim != 3:
        raise ValueError("Expected a [batch, height, width] tensor")
    return value.bool()


def evaluate_segmentation(prediction: torch.Tensor, target: torch.Tensor) -> Mapping[str, float]:
    pred, truth = _as_batch(prediction), _as_batch(target)
    if pred.shape != truth.shape:
        raise ValueError(f"Prediction and target shapes differ: {pred.shape} vs {truth.shape}")
    tp = (pred & truth).sum(dim=(1, 2)).float()
    fp = (pred & ~truth).sum(dim=(1, 2)).float()
    fn = (~pred & truth).sum(dim=(1, 2)).float()

    def ratio(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        return torch.where(denominator == 0, torch.ones_like(denominator), numerator / denominator)

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    iou = ratio(tp, tp + fp + fn)
    dice = ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "dice": float(dice.mean()),
        "iou": float(iou.mean()),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(dice.mean()),
    }


def dice_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return evaluate_segmentation(prediction, target)["dice"]


def iou_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return evaluate_segmentation(prediction, target)["iou"]


def precision_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return evaluate_segmentation(prediction, target)["precision"]


def recall_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return evaluate_segmentation(prediction, target)["recall"]


def f1_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return evaluate_segmentation(prediction, target)["f1"]
