# Satellite Road Segmentation (DeepGlobe + SegFormer-B0)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Vishwanath-V6/ISRO_hac/blob/main/notebooks/02_model_training.ipynb)

End-to-end binary road segmentation pipeline on the DeepGlobe Road Extraction dataset (6,226 labelled `1024×1024` image–mask pairs) using pretrained SegFormer-B0 (`nvidia/segformer-b0-finetuned-ade-512-512`), AdamW, weighted cross-entropy, MLflow experiment tracking, and failure-mode error analysis (shadows, tree/canopy occlusion, and road fragmentation).

## Repository Structure

- [src/retrieval.py](src/retrieval.py): Deterministic `*_sat.*` / `*_mask.*` discovery, image–mask integrity checks, KaggleHub fallback, and lazy `DeepGlobeDataset`.
- [src/preprocessing.py](src/preprocessing.py): Paired RGB/grayscale conversion, label-safe resizing (bilinear image / nearest-neighbor mask), ImageNet normalization.
- [src/model_utils.py](src/model_utils.py): Device selection and checkpoint save/load helpers.
- [src/inference.py](src/inference.py): `load_road_model` and `predict_image` returning `(binary_mask, probability_map)`.
- [src/evaluation.py](src/evaluation.py): Batch IoU, Dice/F1, precision, and recall metrics.
- [src/error_analysis.py](src/error_analysis.py): Quantitative and visual diagnostics for shadow misses, vegetation/tree occlusion, connected-component fragmentation, and centerline skeleton recall.
- [scripts/evaluate_and_report.py](scripts/evaluate_and_report.py): Evaluates the saved checkpoint, writes `reports/evaluation_summary.json` and figures under `reports/figures/`, and generates `reports/final_report.pdf`.
- [notebooks/](notebooks/): Preprocessing (`01`), Colab GPU training (`02`), evaluation & error analysis (`03`), and inference demo (`04`).

## Run Training in Colab (GPU)

1. Open [notebooks/02_model_training.ipynb](notebooks/02_model_training.ipynb) in Colab with a GPU runtime.
2. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` to Colab Secrets if `data/DeepGlobe_Road/` is not already present.
3. Run all cells. Best weights save to `models/saved_model/road_segformer/`, MLflow logs to `mlruns/`, and `road_segformer.zip` is downloaded automatically.

## Run Evaluation, Error Analysis & Report Generation Locally

Place `road_segformer.zip` (or the extracted `models/saved_model/road_segformer/` and `mlruns/` folders) in the project root, then run:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_and_report.py
```

This outputs:
- `reports/evaluation_summary.json`
- `reports/figures/error_breakdown.png`
- `reports/figures/error_analysis_grid.png`
- `reports/figures/inference_demo.png`
- `reports/final_report.pdf`

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
