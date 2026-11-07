# Milestone 1: Satellite Road Segmentation

This repository prepares a binary road-segmentation pipeline for the
DeepGlobe Road Extraction dataset. It is intentionally limited to image
preprocessing, segmentation inference, and evaluation. Architecture selection and hyperparameter searches remain future work.
The fine-tuning workflow is prepared in `notebooks/02_model_training.ipynb`,
but has not been run.

## Files and data flow

```text
data/DeepGlobe_Road/
  train/                 paired satellite images and masks
  valid/, test/          satellite images; masks may be unavailable
src/
  preprocessing.py       preprocess_pair: RGB image + mask -> tensors
  retrieval.py           discover_pairs, validation, and lazy DataLoader dataset
  model_utils.py         device selection and checkpoint save/load
  inference.py           model logits -> probability map and binary mask
  evaluation.py          batch Dice, IoU, precision, recall, and F1
app.py                   command-line placeholder until a model is selected
api.py                   FastAPI health endpoint and explicit unconfigured response
main.py                  compatibility entry point that calls app.py
metrics.py               compatibility names for the historical experiments
datasets/deepglobe.py    compatibility import for the consolidated dataset
notebooks/               preprocessing, training, evaluation, and inference demos
models/saved_model/      future checkpoints; contents are ignored by Git
reports/final_report.pdf milestone report placeholder
data/sample_data.csv     small example of the dataset index format
```

For a labelled sample, the flow is:

1. `discover_pairs` finds `*_sat.*` files and matching `*_mask.png` or
   `*_mask.jpg` files by filename.
2. `DeepGlobeDataset` stores only paths. `__getitem__` opens one pair on
   demand, converts the image to RGB and the mask to grayscale.
3. `preprocess_pair` applies optional paired augmentation and configurable
   resizing. Images use bilinear interpolation and masks use nearest-neighbor
   interpolation so labels remain discrete. Images become normalized
   float tensors `[3, H, W]`; masks become `long` tensors `[H, W]` containing
   only `0` and `1`.
4. A future model receives a batch from `DataLoader`. `predict_image` applies
   the same preprocessing, accepts either a tensor of logits or an object with
   `.logits`, and returns `(mask, probability)` at the original image size.
5. `evaluate_segmentation` compares prediction and target tensors and returns
   mean metrics as a dictionary.

## Installation

From the project root, create or activate a virtual environment and install
the declared dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The project requires Python, PyTorch, torchvision, Pillow, and FastAPI.
`uvicorn` is included for serving the API. The DeepGlobe archive and extracted
dataset are deliberately excluded from Git; place the dataset under
`data/DeepGlobe_Road/`.

## Commands

Compile and validate imports:

```powershell
python -m compileall src app.py api.py main.py
python -c "import src.retrieval, src.preprocessing, src.model_utils, src.inference, src.evaluation, api; print('imports passed')"
```

Inspect the training split and one batch:

```powershell
python -c "from src.retrieval import DeepGlobeDataset; from torch.utils.data import DataLoader; d=DeepGlobeDataset('data/DeepGlobe_Road', 'train'); print(len(d)); print(next(iter(DataLoader(d, batch_size=2)))[0].shape)"
```

Run the command-line entry point:

```powershell
python app.py
```

It prints help. Passing `--image` reports that no trained model is configured;
it does not fabricate a prediction.

Run the API locally:

```powershell
uvicorn api:app --reload
```

`GET /health` returns `{"status":"ok","model":"not_configured"}`.
`POST /predict` returns HTTP 503 until a future trained model is wired in.

## Current status

Implemented and verified: deterministic pair discovery, optional exhaustive
pair validation, lazy loading, RGB/mask handling, label-safe resizing,
DataLoader batching, device selection, checkpoint helpers, mock-compatible
inference, and controlled segmentation metrics. Existing historical
SegFormer and road-weight scripts are preserved for provenance but are not
part of the active pipeline and must not be run as part of this milestone.

Implemented but not executed: the two-phase SegFormer fine-tuning notebook.
It requires the local Hugging Face checkpoint described in that notebook.
Not implemented: architecture selection, optimized weights, occlusion
augmentation/benchmarking, and production prediction API model wiring.
