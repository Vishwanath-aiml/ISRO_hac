"""Paired image/mask preprocessing with label-safe spatial operations."""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from PIL import Image
import torch
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


PairAugmentation = Callable[[Image.Image, Image.Image], tuple[Image.Image, Image.Image]]


@dataclass
class SegmentationPreprocessor:
    size: Optional[Tuple[int, int]] = (512, 512)
    normalize: bool = True
    image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    augmentation: Optional[PairAugmentation] = None

    def __call__(
        self, image: Image.Image, mask: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image = image.convert("RGB")
        mask = mask.convert("L")
        if self.augmentation is not None:
            image, mask = self.augmentation(image, mask)
        if self.size is not None:
            height, width = self.size
            image = TF.resize(image, [height, width], InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [height, width], InterpolationMode.NEAREST)
        image_tensor = TF.to_tensor(image)
        if self.normalize:
            image_tensor = TF.normalize(image_tensor, self.image_mean, self.image_std)
        mask_tensor = (TF.pil_to_tensor(mask).squeeze(0) > 0).to(torch.long)
        return image_tensor, mask_tensor
