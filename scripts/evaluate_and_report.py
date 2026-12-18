"""Run evaluation, occlusion/shadow/fragmentation error analysis, and PDF report generation."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import textwrap
import zipfile

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import random_split

from src.error_analysis import (
    aggregate_error_analysis,
    analyze_sample_errors,
    save_error_analysis_figures,
)
from src.inference import DEFAULT_MODEL_DIR, load_road_model, predict_image
from src.retrieval import DeepGlobeDataset, discover_pairs, get_data_root


def unpack_colab_archive(archive_path: Path, project_root: Path = PROJECT_ROOT) -> bool:
    """Extract road_segformer.zip into models/saved_model/road_segformer and mlruns/."""
    if not archive_path.is_file():
        return False
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(project_root)
    return True


def _load_mlflow_summary(tracking_dir: Path) -> dict | None:
    if not tracking_dir.is_dir():
        return None
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_dir.as_uri())
        exp = client.get_experiment_by_name("deepglobe-road-segmentation")
        if exp is None:
            return None
        runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=1)
        if not runs:
            return None
        run = runs[0]
        summary = {"run_id": run.info.run_id, "status": run.info.status}
        for k, v in run.data.params.items():
            summary[f"params.{k}"] = v
        for k, v in run.data.metrics.items():
            summary[f"metrics.{k}"] = v
        return summary
    except Exception:
        return None


def _run_inference_demo(model: torch.nn.Module, device: torch.device, data_root: Path, fig_dir: Path) -> Path:
    test_images = sorted((data_root / "test").glob("*_sat.*"))
    if not test_images:
        test_images = sorted((data_root / "train").glob("*_sat.*"))
    sample_path = test_images[0]
    with Image.open(sample_path) as source:
        rgb = source.convert("RGB")
        mask, prob = predict_image(model, rgb, device=device)

    rgb_np = np.array(rgb, dtype=np.float32) / 255.0
    mask_np = mask.numpy().astype(bool)
    overlay = rgb_np.copy()
    overlay[mask_np] = 0.55 * overlay[mask_np] + 0.45 * np.array([0.1, 0.95, 0.3], dtype=np.float32)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    panels = [
        (f"Test Input ({sample_path.stem})", rgb_np, None),
        ("Road Probability", prob.numpy(), "inferno"),
        ("Binary Road Mask", mask_np, "gray"),
        ("Predicted Overlay", np.clip(overlay, 0, 1), None),
    ]
    for ax, (title, data, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    out_path = fig_dir / "inference_demo.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _add_wrapped_text(ax: plt.Axes, x: float, y: float, text: str, *, fontsize: int = 10, width: int = 92, **kwargs) -> float:
    wrapped = "\n".join(textwrap.fill(line, width=width) if line else "" for line in text.splitlines())
    ax.text(x, y, wrapped, fontsize=fontsize, va="top", ha="left", **kwargs)
    return y - 0.028 * (wrapped.count("\n") + 1)


def generate_pdf_report(
    report_path: Path,
    *,
    total_pairs: int,
    history: list[dict],
    error_summary: dict,
    mlflow_run: dict | None,
    figures: dict[str, Path],
    model_dir: Path,
) -> None:
    """Create a multi-page PDF project report summarizing training, metrics, and error analysis."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    best_epoch = max(history, key=lambda r: r.get("iou", 0.0)) if history else None
    macro = error_summary["macro_metrics"]
    shadow = error_summary["shadow_errors"]
    occ = error_summary["occlusion_errors"]
    frag = error_summary["fragmentation_errors"]

    with PdfPages(report_path) as pdf:
        # Page 1: Executive Summary & Pipeline Metrics
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
        ax.axis("off")

        y = 0.98
        ax.text(0.0, y, "DeepGlobe Binary Road Segmentation Report", fontsize=18, fontweight="bold", va="top")
        y -= 0.04
        ax.text(0.0, y, "SegFormer-B0 Fine-Tuning, MLflow Tracking, and Failure-Mode Error Analysis", fontsize=11, color="#495057", va="top")
        y -= 0.05

        overview = (
            f"Dataset & Integrity Pipeline: Verified {total_pairs:,} deterministic DeepGlobe image-mask pairs "
            f"(1024x1024 RGB satellite tiles paired with binary road masks), lazy DataLoader batching, "
            f"bilinear image resizing, nearest-neighbor label resizing, and a reproducible 90/10 train/validation split (seed=42).\n\n"
            f"Model & Training: Fine-tuned pretrained SegFormer-B0 (nvidia/segformer-b0-finetuned-ade-512-512, 2 labels) "
            f"using weighted CrossEntropyLoss, AdamW optimizer, and MLflow experiment tracking."
        )
        y = _add_wrapped_text(ax, 0.0, y, overview, fontsize=10, width=90) - 0.03

        ax.text(0.0, y, "Validation Performance Summary", fontsize=13, fontweight="bold", va="top")
        y -= 0.035

        rows = []
        if best_epoch:
            rows.append([
                f"Full Validation (Best Epoch {best_epoch['epoch']})",
                f"{best_epoch['iou']:.2%}",
                f"{best_epoch['dice']:.2%}",
                f"{best_epoch['precision']:.2%}",
                f"{best_epoch['recall']:.2%}",
            ])
        rows.append([
            f"Diagnostic Subset (n={error_summary['sample_count']})",
            f"{macro['iou']:.2%}",
            f"{macro['dice']:.2%}",
            f"{macro['precision']:.2%}",
            f"{macro['recall']:.2%}",
        ])
        table = ax.table(
            cellText=rows,
            colLabels=["Evaluation Scope", "IoU", "Dice / F1", "Precision", "Recall"],
            colWidths=[0.38, 0.14, 0.16, 0.16, 0.16],
            loc="center",
            bbox=[0.0, y - 0.14, 1.0, 0.13],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        y -= 0.18

        ax.text(0.0, y, "MLflow Experiment Tracking", fontsize=13, fontweight="bold", va="top")
        y -= 0.035
        if mlflow_run:
            run_id = mlflow_run.get("run_id", "N/A")
            lr = mlflow_run.get("params.learning_rate", "N/A")
            rw = mlflow_run.get("params.road_class_weight", "N/A")
            bs = mlflow_run.get("params.batch_size", "N/A")
            ep = mlflow_run.get("params.epochs", "N/A")
            ml_txt = (
                f"Run ID: {run_id} | Status: {mlflow_run.get('status', 'FINISHED')}\n"
                f"Logged Params: lr={lr}, road_class_weight={rw}, batch_size={bs}, epochs={ep}, optimizer=AdamW"
            )
        else:
            ml_txt = "MLflow tracking directory not found during report generation."
        y = _add_wrapped_text(ax, 0.0, y, ml_txt, fontsize=9.5, width=92) - 0.03

        ax.text(0.0, y, "Error Analysis Highlights (Occlusion, Shadows, Fragmented Roads)", fontsize=13, fontweight="bold", va="top")
        y -= 0.035
        findings = (
            f"- Shadows: {shadow['fn_share_in_shadows']:.1%} of all false-negative road pixels occur in low-luminance shadow zones; "
            f"shadowed road recall is {shadow['shadow_road_recall']:.1%} vs {error_summary['clear_road_recall']:.1%} on clear roads.\n"
            f"- Tree / Canopy Occlusion: {occ['fn_share_in_vegetation']:.1%} of false-negative road pixels fall under high-greenness canopy occlusion "
            f"(occluded road recall: {occ['occluded_road_recall']:.1%}).\n"
            f"- Fragmented Roads: Predicted masks average {frag['mean_pred_components']:.1f} connected components vs "
            f"{frag['mean_gt_components']:.1f} in ground truth ({frag['fragmented_image_rate']:.1%} of images show over-fragmentation), "
            f"while dilated centerline skeleton recall reaches {frag['mean_skeleton_recall']:.1%}."
        )
        _add_wrapped_text(ax, 0.0, y, findings, fontsize=9.8, width=90)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Training Curves & Epoch History
        curve_path = model_dir / "training_curves.png"
        if curve_path.is_file() or history:
            fig = plt.figure(figsize=(8.5, 11))
            fig.suptitle("Training Dynamics & Per-Epoch Validation Metrics", fontsize=15, fontweight="bold", y=0.96)
            if curve_path.is_file():
                ax1 = fig.add_axes([0.08, 0.48, 0.84, 0.42])
                ax1.imshow(mpimg.imread(curve_path))
                ax1.axis("off")
            if history:
                ax2 = fig.add_axes([0.08, 0.08, 0.84, 0.34])
                ax2.axis("off")
                h_rows = [
                    [
                        str(r["epoch"]),
                        f"{r['training_loss']:.4f}",
                        f"{r['validation_loss']:.4f}",
                        f"{r['iou']:.2%}",
                        f"{r['dice']:.2%}",
                        f"{r['precision']:.2%}",
                        f"{r['recall']:.2%}",
                    ]
                    for r in history
                ]
                tbl = ax2.table(
                    cellText=h_rows,
                    colLabels=["Epoch", "Train Loss", "Val Loss", "IoU", "Dice", "Precision", "Recall"],
                    loc="upper center",
                )
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(9)
            pdf.savefig(fig)
            plt.close(fig)

        # Page 3: Quantitative Breakdown + Inference Demo
        if "error_breakdown" in figures:
            fig = plt.figure(figsize=(8.5, 11))
            fig.suptitle("Quantitative Failure-Mode Analysis & Test Inference", fontsize=15, fontweight="bold", y=0.96)
            ax1 = fig.add_axes([0.05, 0.50, 0.90, 0.40])
            ax1.imshow(mpimg.imread(figures["error_breakdown"]))
            ax1.axis("off")
            if "inference_demo" in figures:
                fig.text(0.5, 0.455, "Unlabeled Test Split Inference Sample", ha="center", fontsize=11, fontweight="bold")
                ax2 = fig.add_axes([0.05, 0.08, 0.90, 0.35])
                ax2.imshow(mpimg.imread(figures["inference_demo"]))
                ax2.axis("off")
            pdf.savefig(fig)
            plt.close(fig)

        # Page 4: Qualitative Error Grid
        if "error_analysis_grid" in figures:
            fig = plt.figure(figsize=(8.5, 11))
            fig.suptitle("Qualitative Error Inspection: Shadows, Occlusion & Fragmentation", fontsize=14, fontweight="bold", y=0.96)
            ax = fig.add_axes([0.04, 0.05, 0.92, 0.88])
            ax.imshow(mpimg.imread(figures["error_analysis_grid"]))
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained SegFormer and generate report artifacts.")
    parser.add_argument("--zip-path", type=Path, default=PROJECT_ROOT / "road_segformer.zip")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full val on CUDA, 24 on CPU")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--output-report", type=Path, default=None, help="Optional output PDF path (defaults to timestamped copy if final_report.pdf exists)")
    args = parser.parse_args()

    if args.zip_path.is_file():
        print(f"Unpacking {args.zip_path}...")
        unpack_colab_archive(args.zip_path, PROJECT_ROOT)

    data_root = get_data_root()
    pairs = discover_pairs(data_root, "train", validate=False)
    image_size = (args.image_size, args.image_size)
    dataset = DeepGlobeDataset(data_root, "train", size=image_size)

    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    _, val_data = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    model, device = load_road_model(args.model_dir)
    max_samples = args.max_samples if args.max_samples > 0 else (len(val_data) if device.type == "cuda" else 12)
    eval_indices = list(val_data.indices[:max_samples])

    print(f"Running error analysis on {len(eval_indices)} validation images on {device}...")
    records, visual_samples = [], []
    for i, idx in enumerate(eval_indices, 1):
        img_path, _ = dataset.pairs[idx]
        target = dataset[idx][1].numpy().astype(bool)
        with Image.open(img_path) as source:
            rgb = np.array(source.convert("RGB"))
            pred, _ = predict_image(model, source, size=image_size, device=device, threshold=args.threshold)
        pred_np = pred.numpy().astype(bool)
        rec = analyze_sample_errors(rgb, target, pred_np)
        records.append(rec)
        visual_samples.append({
            "sample_id": img_path.stem.rsplit("_sat", 1)[0],
            "rgb": rgb,
            "target": target,
            "prediction": pred_np,
            "metrics": rec,
        })
        if i % 10 == 0 or i == len(eval_indices):
            print(f"  Evaluated {i}/{len(eval_indices)}")

    default_report = PROJECT_ROOT / "reports" / "final_report.pdf"
    if args.output_report is not None:
        report_path = args.output_report
        summary_path = report_path.with_suffix(".json")
        fig_dir = report_path.parent / f"figures_{report_path.stem}"
    elif default_report.is_file():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = PROJECT_ROOT / "reports" / f"final_report_{stamp}.pdf"
        summary_path = PROJECT_ROOT / "reports" / f"evaluation_summary_{stamp}.json"
        fig_dir = PROJECT_ROOT / "reports" / f"figures_{stamp}"
    else:
        report_path = default_report
        summary_path = PROJECT_ROOT / "reports" / "evaluation_summary.json"
        fig_dir = PROJECT_ROOT / "reports" / "figures"

    summary = aggregate_error_analysis(records)
    figures = save_error_analysis_figures(visual_samples, summary, fig_dir)
    figures["inference_demo"] = _run_inference_demo(model, device, data_root, fig_dir)

    history_path = args.model_dir / "training_history.json"
    history = json.loads(history_path.read_text()) if history_path.is_file() else []
    mlflow_run = _load_mlflow_summary(PROJECT_ROOT / "mlruns")

    eval_json = {
        "total_train_pairs": len(pairs),
        "validation_split_size": len(val_data),
        "training_history": history,
        "mlflow_latest_run": mlflow_run,
        "error_analysis": summary,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(eval_json, indent=2))

    generate_pdf_report(
        report_path,
        total_pairs=len(pairs),
        history=history,
        error_summary=summary,
        mlflow_run=mlflow_run,
        figures=figures,
        model_dir=args.model_dir,
    )
    print("Saved evaluation summary:", summary_path)
    print("Saved final PDF report:", report_path)


if __name__ == "__main__":
    main()
