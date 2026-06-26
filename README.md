# Route Resilience: Occlusion-Robust Road Extraction

A PyTorch implementation of a road segmentation pipeline for satellite imagery.

## Current Progress

### Implemented

* Project structure initialization
* Custom `DeepGlobeDataset` class
* Lazy loading of satellite images and segmentation masks
* Automatic pairing of image-mask samples
* Dataset validation and loading tests
* PyTorch `DataLoader`
* SegFormer model integration
* GPU (CUDA) support
* Prediction visualization

## Datasets

Current implementation uses the DeepGlobe Road Extraction dataset.

Expected directory structure:

```text
data/
└── DeepGlobe_Road/
    ├── train/
    ├── valid/
    └── test/
```
