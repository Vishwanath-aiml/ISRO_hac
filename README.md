# Milestone 1: Occlusion-Robust Satellite Road Segmentation

This repository prepares a binary road-segmentation workflow for the DeepGlobe
Road Extraction dataset. Training, architecture selection, weight searches and
occlusion experiments are deliberately deferred.

`src/retrieval.py` discovers and validates image/mask pairs and provides a lazy
`DeepGlobeDataset` for PyTorch `DataLoader`. `src/preprocessing.py` applies
label-safe paired resizing and optional augmentation. `src/model_utils.py`,
`src/inference.py` and `src/evaluation.py` are architecture-agnostic utilities
for future model work.

The dataset is expected at `data/DeepGlobe_Road/{train,valid,test}`. The
training split contains masks; public test/validation images may be unpaired,
so use `require_masks=False` when appropriate.

## Quick verification

```powershell
python -m compileall src app.py api.py
python -c "from src.retrieval import DeepGlobeDataset; print(len(DeepGlobeDataset('data/DeepGlobe_Road', 'train')))"
```

The checked-in `data/sample_data.csv` is only a small index example. Dataset
archives, virtual environments and future checkpoints are excluded by
`.gitignore`.
