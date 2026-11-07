"""Binary segmentation metrics independent of training."""

import torch


def _batch_masks(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if value.ndim != 3:
        raise ValueError("Expected a [batch, height, width] tensor")
    return value.bool()


def evaluate_segmentation(
    prediction: torch.Tensor, target: torch.Tensor
) -> dict[str, float]:
    """Return mean Dice, IoU, precision, recall, and F1 for a batch."""
    prediction = _batch_masks(prediction)
    target = _batch_masks(target)
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes differ: {prediction.shape} vs {target.shape}"
        )

    true_positive = (prediction & target).sum(dim=(1, 2)).float()
    false_positive = (prediction & ~target).sum(dim=(1, 2)).float()
    false_negative = (~prediction & target).sum(dim=(1, 2)).float()

    def safe_divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        return torch.where(
            denominator == 0, torch.ones_like(denominator), numerator / denominator
        )

    precision = safe_divide(true_positive, true_positive + false_positive)
    recall = safe_divide(true_positive, true_positive + false_negative)
    iou = safe_divide(
        true_positive, true_positive + false_positive + false_negative
    )
    dice = safe_divide(
        2 * true_positive,
        2 * true_positive + false_positive + false_negative,
    )
    return {
        "dice": float(dice.mean()),
        "iou": float(iou.mean()),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(dice.mean()),
    }
