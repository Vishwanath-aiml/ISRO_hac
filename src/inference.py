"""Architecture-agnostic single-image segmentation inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from .model_utils import select_device
from .preprocessing import SegmentationPreprocessor


@dataclass
class Prediction:
    mask: torch.Tensor
    probability: torch.Tensor


def _logits(output: Any) -> torch.Tensor:
    logits = output.logits if hasattr(output, "logits") else output
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
        raise ValueError("Model output must be a [batch, classes, height, width] tensor")
    return logits


def predict_image(
    model: nn.Module,
    image: str | Path | Image.Image,
    *,
    preprocessor: SegmentationPreprocessor | None = None,
    device: torch.device | None = None,
    threshold: float = 0.5,
) -> Prediction:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    processor = preprocessor or SegmentationPreprocessor()
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            original_size = source.size
            tensor, _ = processor(source.convert("RGB"), Image.new("L", source.size))
    else:
        original_size = image.size
        tensor, _ = processor(image.convert("RGB"), Image.new("L", image.size))
    run_device = device or select_device()
    model = model.to(run_device).eval()
    with torch.inference_mode():
        logits = _logits(model(tensor.unsqueeze(0).to(run_device)))
        logits = F.interpolate(
            logits, size=(original_size[1], original_size[0]), mode="bilinear", align_corners=False
        )
        if logits.shape[1] == 1:
            probability = torch.sigmoid(logits[:, 0])
        else:
            probability = torch.softmax(logits, dim=1)[:, 1]
    probability = probability[0].cpu()
    return Prediction(mask=(probability >= threshold).to(torch.long), probability=probability)
