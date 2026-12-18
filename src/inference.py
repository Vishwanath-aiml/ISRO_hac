"""Single-image segmentation inference."""

from pathlib import Path
from typing import Any

from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from .model_utils import select_device
from .preprocessing import preprocess_pair


DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "saved_model"
    / "road_segformer"
)


def load_road_model(
    checkpoint_dir: str | Path = DEFAULT_MODEL_DIR,
) -> tuple[nn.Module, torch.device]:
    """Load a fine-tuned SegFormer saved with ``save_pretrained``."""
    checkpoint_dir = Path(checkpoint_dir)
    if not (checkpoint_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Trained model not found in {checkpoint_dir}. Run the training notebook first."
        )

    from transformers import SegformerForSemanticSegmentation

    device = select_device()
    model = SegformerForSemanticSegmentation.from_pretrained(
        checkpoint_dir,
        local_files_only=True,
    )
    if model.config.num_labels != 2:
        raise ValueError("The saved model must have two labels: background and road.")
    model = model.to(device).eval()
    return model, device


def predict_image(
    model: nn.Module,
    image: str | Path | Image.Image,
    *,
    size: tuple[int, int] = (1024, 1024),
    normalize: bool = True,
    device: torch.device | None = None,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a binary road mask and probability map at the input resolution."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            original_size = source.size
            image = source.convert("RGB")
            tensor, _ = preprocess_pair(
                image, Image.new("L", original_size), size=size, normalize=normalize
            )
    else:
        original_size = image.size
        tensor, _ = preprocess_pair(
            image.convert("RGB"),
            Image.new("L", original_size),
            size=size,
            normalize=normalize,
        )

    run_device = device or select_device()
    model = model.to(run_device).eval()
    with torch.inference_mode():
        output: Any = model(tensor.unsqueeze(0).to(run_device))
        logits = output.logits if hasattr(output, "logits") else output
        if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
            raise ValueError("Model output must be a [batch, classes, height, width] tensor")
        logits = F.interpolate(
            logits,
            size=(original_size[1], original_size[0]),
            mode="bilinear",
            align_corners=False,
        )
        probability = (
            torch.sigmoid(logits[:, 0])
            if logits.shape[1] == 1
            else torch.softmax(logits, dim=1)[:, 1]
        )

    probability = probability[0].cpu()
    return (probability >= threshold).to(torch.long), probability
