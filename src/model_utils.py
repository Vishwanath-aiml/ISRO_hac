"""Architecture-agnostic model, device, and checkpoint utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int = 2
    checkpoint_path: Path | None = None


def select_device(preference: str = "auto") -> torch.device:
    if preference not in {"auto", "cpu", "cuda"}:
        raise ValueError("preference must be 'auto', 'cpu', or 'cuda'")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def initialize_model(
    factory: Callable[[ModelConfig], nn.Module], config: ModelConfig | None = None
) -> nn.Module:
    """Build a model supplied by a future architecture-selection decision."""
    return factory(config or ModelConfig())


def load_checkpoint(
    model: nn.Module, checkpoint_path: str | Path, *, device: torch.device | None = None
) -> Mapping[str, Any]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location=device or "cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"Checkpoint does not contain a model state dict: {path}")
    model.load_state_dict(state_dict)
    return checkpoint if isinstance(checkpoint, Mapping) else {"model_state_dict": checkpoint}


def save_checkpoint(
    model: nn.Module, path: str | Path, *, epoch: int | None = None, **metadata: Any
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"model_state_dict": model.state_dict(), **metadata}
    if epoch is not None:
        payload["epoch"] = epoch
    torch.save(payload, destination)
