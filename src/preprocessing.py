"""Paired image and mask preprocessing."""

from typing import Callable, Optional

from PIL import Image
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


PairAugmentation = Callable[[Image.Image, Image.Image], tuple[Image.Image, Image.Image]]


def preprocess_pair(
    image: Image.Image,
    mask: Image.Image,
    *,
    size: Optional[tuple[int, int]] = (1024, 1024),
    normalize: bool = True,
    augmentation: Optional[PairAugmentation] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert one RGB image and one binary mask into model-ready tensors."""
    image = image.convert("RGB")
    mask = mask.convert("L")
    if augmentation is not None:
        image, mask = augmentation(image, mask)
    if size is not None:
        image = TF.resize(image, size, InterpolationMode.BILINEAR)
        mask = TF.resize(mask, size, InterpolationMode.NEAREST)

    image_tensor = TF.to_tensor(image)
    if normalize:
        image_tensor = TF.normalize(
            image_tensor,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
    mask_tensor = (TF.pil_to_tensor(mask).squeeze(0) > 0).to(torch.long)
    return image_tensor, mask_tensor
