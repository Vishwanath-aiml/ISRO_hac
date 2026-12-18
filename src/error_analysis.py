"""Diagnostic error analysis for road segmentation: occlusion, shadows, and fragmentation."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def _to_unit_rgb(rgb: np.ndarray) -> np.ndarray:
    array = np.asarray(rgb, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected RGB image [H, W, 3], got {array.shape}")
    if array.max() > 1.0:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def _safe_ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    return float(numerator / denominator) if denominator > 0 else default


def detect_shadow_mask(rgb: np.ndarray, brightness_threshold: float = 0.25) -> np.ndarray:
    """Flag dark shadow pixels using ITU-R BT.601 luminance."""
    unit = _to_unit_rgb(rgb)
    luminance = 0.299 * unit[..., 0] + 0.587 * unit[..., 1] + 0.114 * unit[..., 2]
    return luminance < brightness_threshold


def detect_vegetation_mask(rgb: np.ndarray, exg_threshold: float = 0.08) -> np.ndarray:
    """Flag vegetation/tree-canopy occlusion using Excess Green (ExG) index."""
    unit = _to_unit_rgb(rgb)
    r, g, b = unit[..., 0], unit[..., 1], unit[..., 2]
    exg = 2.0 * g - r - b
    return (exg > exg_threshold) & (g > r) & (g > b)


def analyze_fragmentation(
    prediction: np.ndarray,
    target: np.ndarray,
    min_component_pixels: int = 64,
) -> dict[str, float]:
    """Measure topological fragmentation and skeleton recall of predicted road masks."""
    pred_bool = np.asarray(prediction, dtype=bool)
    target_bool = np.asarray(target, dtype=bool)
    structure = np.ones((3, 3), dtype=int)

    _, gt_components = ndimage.label(target_bool, structure=structure)
    pred_labels, pred_components = ndimage.label(pred_bool, structure=structure)

    small_fp_pixels = 0
    if pred_components > 0:
        counts = np.bincount(pred_labels.ravel())
        overlap_labels = np.unique(pred_labels[pred_bool & target_bool])
        overlap_set = set(int(lbl) for lbl in overlap_labels if lbl > 0)
        for comp_id in range(1, pred_components + 1):
            if counts[comp_id] < min_component_pixels and comp_id not in overlap_set:
                small_fp_pixels += int(counts[comp_id])

    pred_pixels = int(pred_bool.sum())
    if target_bool.any():
        gt_skeleton = skeletonize(target_bool)
        pred_dilated = ndimage.binary_dilation(pred_bool, structure=structure, iterations=2)
        skeleton_pixels = int(gt_skeleton.sum())
        skeleton_covered = int((gt_skeleton & pred_dilated).sum())
        skeleton_recall = _safe_ratio(skeleton_covered, skeleton_pixels, default=1.0)
    else:
        skeleton_recall = 1.0 if not pred_bool.any() else 0.0

    return {
        "gt_components": float(gt_components),
        "pred_components": float(pred_components),
        "component_ratio": _safe_ratio(pred_components, max(gt_components, 1), default=1.0),
        "small_fp_fragment_ratio": _safe_ratio(small_fp_pixels, pred_pixels, default=0.0),
        "skeleton_recall": skeleton_recall,
    }


def analyze_sample_errors(
    rgb: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float]:
    """Compute segmentation metrics and error breakdown across shadow, occlusion, and fragmentation."""
    target_bool = np.asarray(target, dtype=bool)
    pred_bool = np.asarray(prediction, dtype=bool)

    tp_mask = pred_bool & target_bool
    fp_mask = pred_bool & ~target_bool
    fn_mask = ~pred_bool & target_bool

    tp = float(tp_mask.sum())
    fp = float(fp_mask.sum())
    fn = float(fn_mask.sum())

    iou = _safe_ratio(tp, tp + fp + fn, default=1.0)
    dice = _safe_ratio(2.0 * tp, 2.0 * tp + fp + fn, default=1.0)
    precision = _safe_ratio(tp, tp + fp, default=1.0)
    recall = _safe_ratio(tp, tp + fn, default=1.0)

    shadow_mask = detect_shadow_mask(rgb)
    veg_mask = detect_vegetation_mask(rgb)
    clear_mask = ~(shadow_mask | veg_mask)

    fn_shadow = float((fn_mask & shadow_mask).sum())
    fp_shadow = float((fp_mask & shadow_mask).sum())
    fn_veg = float((fn_mask & veg_mask).sum())
    fp_veg = float((fp_mask & veg_mask).sum())

    road_shadow = float((target_bool & shadow_mask).sum())
    road_veg = float((target_bool & veg_mask).sum())
    road_clear = float((target_bool & clear_mask).sum())

    frag = analyze_fragmentation(pred_bool, target_bool)

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "road_pixels": float(target_bool.sum()),
        "shadow_road_pixels": road_shadow,
        "occluded_road_pixels": road_veg,
        "clear_road_pixels": road_clear,
        "fn_shadow_pixels": fn_shadow,
        "fp_shadow_pixels": fp_shadow,
        "fn_occlusion_pixels": fn_veg,
        "fp_occlusion_pixels": fp_veg,
        "fn_in_shadow_ratio": _safe_ratio(fn_shadow, fn),
        "fp_in_shadow_ratio": _safe_ratio(fp_shadow, fp),
        "fn_in_occlusion_ratio": _safe_ratio(fn_veg, fn),
        "fp_in_occlusion_ratio": _safe_ratio(fp_veg, fp),
        "shadow_road_recall": _safe_ratio(float((tp_mask & shadow_mask).sum()), road_shadow, default=np.nan),
        "occluded_road_recall": _safe_ratio(float((tp_mask & veg_mask).sum()), road_veg, default=np.nan),
        "clear_road_recall": _safe_ratio(float((tp_mask & clear_mask).sum()), road_clear, default=np.nan),
        **frag,
    }


def aggregate_error_analysis(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sample error records into macro metrics and failure-mode statistics."""
    if not records:
        raise ValueError("Cannot aggregate an empty list of error records")

    def mean_valid(key: str) -> float:
        vals = [float(r[key]) for r in records if not np.isnan(float(r[key]))]
        return float(np.mean(vals)) if vals else 0.0

    total_tp = sum(r["tp_pixels"] for r in records)
    total_fp = sum(r["fp_pixels"] for r in records)
    total_fn = sum(r["fn_pixels"] for r in records)
    total_fn_shadow = sum(r["fn_shadow_pixels"] for r in records)
    total_fp_shadow = sum(r["fp_shadow_pixels"] for r in records)
    total_fn_occ = sum(r["fn_occlusion_pixels"] for r in records)
    total_fp_occ = sum(r["fp_occlusion_pixels"] for r in records)
    total_shadow_road = sum(r["shadow_road_pixels"] for r in records)
    total_occ_road = sum(r["occluded_road_pixels"] for r in records)
    total_clear_road = sum(r["clear_road_pixels"] for r in records)

    # Pixel-weighted recalls by condition
    shadow_tp = total_shadow_road - total_fn_shadow
    occ_tp = total_occ_road - total_fn_occ
    clear_tp = sum(
        r["clear_road_pixels"] * r["clear_road_recall"]
        for r in records
        if not np.isnan(r["clear_road_recall"])
    )

    fragmented_cases = sum(1 for r in records if r["pred_components"] > r["gt_components"])

    return {
        "sample_count": len(records),
        "macro_metrics": {
            "iou": mean_valid("iou"),
            "dice": mean_valid("dice"),
            "precision": mean_valid("precision"),
            "recall": mean_valid("recall"),
        },
        "micro_metrics": {
            "iou": _safe_ratio(total_tp, total_tp + total_fp + total_fn),
            "dice": _safe_ratio(2 * total_tp, 2 * total_tp + total_fp + total_fn),
            "precision": _safe_ratio(total_tp, total_tp + total_fp),
            "recall": _safe_ratio(total_tp, total_tp + total_fn),
        },
        "shadow_errors": {
            "fn_share_in_shadows": _safe_ratio(total_fn_shadow, total_fn),
            "fp_share_in_shadows": _safe_ratio(total_fp_shadow, total_fp),
            "shadow_road_recall": _safe_ratio(shadow_tp, total_shadow_road),
        },
        "occlusion_errors": {
            "fn_share_in_vegetation": _safe_ratio(total_fn_occ, total_fn),
            "fp_share_in_vegetation": _safe_ratio(total_fp_occ, total_fp),
            "occluded_road_recall": _safe_ratio(occ_tp, total_occ_road),
        },
        "clear_road_recall": _safe_ratio(clear_tp, total_clear_road),
        "fragmentation_errors": {
            "mean_gt_components": mean_valid("gt_components"),
            "mean_pred_components": mean_valid("pred_components"),
            "mean_component_ratio": mean_valid("component_ratio"),
            "fragmented_image_rate": fragmented_cases / len(records),
            "mean_small_fp_fragment_ratio": mean_valid("small_fp_fragment_ratio"),
            "mean_skeleton_recall": mean_valid("skeleton_recall"),
        },
    }


def render_error_overlay(rgb: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Create RGB overlay: TP=green, FP=red, FN=blue over dimmed satellite image."""
    base = _to_unit_rgb(rgb) * 0.45
    t = np.asarray(target, dtype=bool)
    p = np.asarray(prediction, dtype=bool)
    overlay = base.copy()
    overlay[p & t] = np.array([0.15, 0.90, 0.25], dtype=np.float32)
    overlay[p & ~t] = np.array([0.95, 0.20, 0.20], dtype=np.float32)
    overlay[~p & t] = np.array([0.20, 0.55, 1.00], dtype=np.float32)
    return (np.clip(overlay, 0.0, 1.0) * 255).astype(np.uint8)


def save_error_analysis_figures(
    samples: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save quantitative error breakdown and qualitative failure-case visual grids."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Quantitative breakdown figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    conditions = ["Clear Road", "Shadowed Road", "Tree-Occluded Road"]
    recalls = [
        summary["clear_road_recall"] * 100,
        summary["shadow_errors"]["shadow_road_recall"] * 100,
        summary["occlusion_errors"]["occluded_road_recall"] * 100,
    ]
    colors = ["#2b8a3e", "#495057", "#d97706"]
    bars = axes[0].bar(conditions, recalls, color=colors, width=0.55)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Road Recall (%)")
    axes[0].set_title("Road Recall Under Visual Degradation")
    axes[0].grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, recalls):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontsize=9)

    frag = summary["fragmentation_errors"]
    categories = [
        "FN in Shadows",
        "FN in Occlusion",
        "Fragmented Img Rate",
        "Skeleton Recall",
    ]
    values = [
        summary["shadow_errors"]["fn_share_in_shadows"] * 100,
        summary["occlusion_errors"]["fn_share_in_vegetation"] * 100,
        frag["fragmented_image_rate"] * 100,
        frag["mean_skeleton_recall"] * 100,
    ]
    bars2 = axes[1].bar(categories, values, color=["#6c757d", "#e67700", "#c92a2a", "#1971c2"], width=0.55)
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Error Attribution & Connectivity")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    for bar, val in zip(bars2, values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    breakdown_path = out / "error_breakdown.png"
    fig.savefig(breakdown_path, dpi=180)
    plt.close(fig)

    # 2. Qualitative grid (Shadow, Occlusion, Fragmentation, Strongest)
    if not samples:
        return {"error_breakdown": breakdown_path}

    shadow_case = max(samples, key=lambda s: s["metrics"]["fn_in_shadow_ratio"])
    occ_case = max(samples, key=lambda s: s["metrics"]["fn_in_occlusion_ratio"])
    frag_case = max(samples, key=lambda s: s["metrics"]["component_ratio"])
    best_case = max(samples, key=lambda s: s["metrics"]["iou"])
    chosen = [
        ("Shadow-Induced Misses", shadow_case),
        ("Tree / Canopy Occlusion", occ_case),
        ("Fragmented Road Network", frag_case),
        ("High-IoU Reference", best_case),
    ]

    fig, axes = plt.subplots(len(chosen), 4, figsize=(14, 3.4 * len(chosen)))
    col_titles = ["Satellite Image", "Ground Truth", "SegFormer Prediction", "TP (Green) / FP (Red) / FN (Blue)"]
    for row_idx, (label, item) in enumerate(chosen):
        rgb = item["rgb"]
        gt = item["target"]
        pred = item["prediction"]
        overlay = render_error_overlay(rgb, gt, pred)
        m = item["metrics"]
        panels = [rgb, gt, pred, overlay]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel, cmap="gray" if col_idx in (1, 2) else None)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
        axes[row_idx, 0].set_ylabel(
            f"{label}\nID: {item['sample_id']}\nIoU {m['iou']:.1%}",
            fontsize=9,
            rotation=0,
            labelpad=65,
            va="center",
        )
        axes[row_idx, 0].axis("on")
        axes[row_idx, 0].set_xticks([])
        axes[row_idx, 0].set_yticks([])

    plt.tight_layout()
    grid_path = out / "error_analysis_grid.png"
    fig.savefig(grid_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {"error_breakdown": breakdown_path, "error_analysis_grid": grid_path}
