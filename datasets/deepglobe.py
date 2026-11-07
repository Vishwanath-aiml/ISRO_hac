"""Backward-compatible import for the consolidated DeepGlobe dataset."""

from src.retrieval import DeepGlobeDataset, PairingError, discover_pairs

__all__ = ["DeepGlobeDataset", "PairingError", "discover_pairs"]