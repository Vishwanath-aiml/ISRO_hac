"""DeepGlobe file discovery, validation, and lazy dataset loading."""

from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset

from .preprocessing import PairAugmentation, preprocess_pair


def get_data_root() -> Path:
    """Find the local dataset or download it from Kaggle in Colab."""
    data_root = Path(__file__).resolve().parents[1] / "data" / "DeepGlobe_Road"
    if (data_root / "train").is_dir():
        return data_root

    try:
        from google.colab import userdata
    except ImportError:
        pass
    else:
        import os

        os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
        os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")

    import kagglehub

    downloaded_root = Path(
        kagglehub.dataset_download("balraj98/deepglobe-road-extraction-dataset")
    )
    if not (downloaded_root / "train").is_dir():
        possible_roots = list(downloaded_root.glob("*/train"))
        if possible_roots:
            downloaded_root = possible_roots[0].parent
    if not (downloaded_root / "train").is_dir():
        raise FileNotFoundError(f"Could not find a train folder in {downloaded_root}")
    return downloaded_root


class PairingError(ValueError):
    """Raised when a dataset contains an invalid image/mask pair."""


def _mask_path(image_path: Path) -> Optional[Path]:
    stem = image_path.name.rsplit("_sat", 1)[0]
    for suffix in ("_mask.png", "_mask.jpg"):
        candidate = image_path.with_name(stem + suffix)
        if candidate.is_file():
            return candidate
    return None


def validate_pair(
    image_path: Path, mask_path: Optional[Path], *, require_mask: bool = True
) -> list[str]:
    """Return detectable problems for one image and mask."""
    try:
        with Image.open(image_path) as image:
            image.load()
            image_size = image.size
    except (OSError, UnidentifiedImageError) as exc:
        return [f"corrupt image {image_path}: {exc}"]

    if mask_path is None:
        return ["missing mask"] if require_mask else []
    try:
        with Image.open(mask_path) as mask:
            mask.load()
            mask_size = mask.size
    except (OSError, UnidentifiedImageError) as exc:
        return [f"corrupt mask {mask_path}: {exc}"]
    if image_size != mask_size:
        return [f"size mismatch {image_path.name} {image_size} vs {mask_path.name} {mask_size}"]
    return []


def discover_pairs(
    root: str | Path,
    split: Optional[str] = None,
    *,
    require_masks: bool = True,
    validate: bool = False,
) -> list[tuple[Path, Optional[Path]]]:
    """Find deterministic DeepGlobe image/mask pairs without loading pixels."""
    directory = Path(root) / split if split else Path(root)
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")

    images = sorted(path for path in directory.glob("*_sat.*") if path.is_file())
    if not images:
        raise PairingError(f"No '*_sat.*' images found in {directory}")

    pairs = [(image, _mask_path(image)) for image in images]
    issues: list[str] = []
    for image_path, mask_path in pairs:
        if mask_path is None and require_masks:
            issues.append(f"missing mask for {image_path.name}")
        if validate:
            issues.extend(validate_pair(image_path, mask_path, require_mask=require_masks))
    if issues:
        preview = "; ".join(issues[:10])
        suffix = " ..." if len(issues) > 10 else ""
        raise PairingError(f"Invalid dataset pairs ({len(issues)} issues): {preview}{suffix}")
    return pairs


class DeepGlobeDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Lazy image/mask dataset for use with a PyTorch DataLoader."""

    def __init__(
        self,
        root: str | Path,
        split: Optional[str] = None,
        *,
        size: Optional[tuple[int, int]] = (1024, 1024),
        normalize: bool = True,
        augmentation: Optional[PairAugmentation] = None,
        require_masks: bool = True,
        validate: bool = False,
    ) -> None:
        self.pairs = discover_pairs(
            root, split, require_masks=require_masks, validate=validate
        )
        self.size = size
        self.normalize = normalize
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        if mask_path is None:
            raise PairingError(f"No mask available for {image_path}")
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            return preprocess_pair(
                image,
                mask,
                size=self.size,
                normalize=self.normalize,
                augmentation=self.augmentation,
            )
