"""DeepGlobe file discovery, validation, and lazy PyTorch dataset loading."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset

from .preprocessing import SegmentationPreprocessor


class PairingError(ValueError):
    """Raised when a dataset contains an invalid image/mask pair."""


@dataclass(frozen=True)
class ImageMaskPair:
    image_path: Path
    mask_path: Optional[Path]


def _mask_candidates(image_path: Path) -> Iterable[Path]:
    stem = image_path.name.rsplit("_sat", 1)[0]
    yield image_path.with_name(f"{stem}_mask.png")
    yield image_path.with_name(f"{stem}_mask.jpg")


def discover_pairs(
    root: str | Path,
    split: Optional[str] = None,
    *,
    require_masks: bool = True,
    validate: bool = False,
) -> list[ImageMaskPair]:
    """Discover deterministic DeepGlobe pairs without loading image pixels."""
    base = Path(root)
    if split:
        base = base / split
    if not base.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {base}")

    images = sorted(p for p in base.glob("*_sat.*") if p.is_file())
    if not images:
        raise PairingError(f"No '*_sat.*' images found in {base}")

    pairs: list[ImageMaskPair] = []
    issues: list[str] = []
    for image_path in images:
        mask_path = next((p for p in _mask_candidates(image_path) if p.is_file()), None)
        if mask_path is None and require_masks:
            issues.append(f"missing mask for {image_path.name}")
        pair = ImageMaskPair(image_path, mask_path)
        if validate:
            issues.extend(validate_pair(pair, require_mask=require_masks))
        pairs.append(pair)
    if issues:
        preview = "; ".join(issues[:10])
        suffix = " ..." if len(issues) > 10 else ""
        raise PairingError(f"Invalid dataset pairs ({len(issues)} issues): {preview}{suffix}")
    return pairs


def validate_pair(pair: ImageMaskPair, *, require_mask: bool = True) -> list[str]:
    """Return all detectable problems for one pair, including corruption."""
    issues: list[str] = []
    try:
        with Image.open(pair.image_path) as image:
            image.load()
            image_size = image.size
    except (OSError, UnidentifiedImageError) as exc:
        return [f"corrupt image {pair.image_path}: {exc}"]

    if pair.mask_path is None:
        return ["missing mask"] if require_mask else []
    try:
        with Image.open(pair.mask_path) as mask:
            mask.load()
            mask_size = mask.size
    except (OSError, UnidentifiedImageError) as exc:
        return [f"corrupt mask {pair.mask_path}: {exc}"]
    if image_size != mask_size:
        issues.append(
            f"size mismatch {pair.image_path.name} {image_size} vs "
            f"{pair.mask_path.name} {mask_size}"
        )
    return issues


class DeepGlobeDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Lazy image/mask dataset compatible with ``torch.utils.data.DataLoader``."""

    def __init__(
        self,
        root: str | Path,
        split: Optional[str] = None,
        *,
        preprocessor: Optional[SegmentationPreprocessor] = None,
        require_masks: bool = True,
        validate: bool = False,
    ) -> None:
        self.pairs = discover_pairs(
            root, split, require_masks=require_masks, validate=validate
        )
        self.preprocessor = preprocessor or SegmentationPreprocessor()
        self.require_masks = require_masks

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[index]
        with Image.open(pair.image_path) as image:
            image = image.convert("RGB")
            if pair.mask_path is None:
                raise PairingError(f"No mask available for {pair.image_path}")
            with Image.open(pair.mask_path) as mask:
                mask = mask.convert("L")
                return self.preprocessor(image, mask)
