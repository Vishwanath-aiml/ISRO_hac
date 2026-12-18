"""Unit and integration tests for the DeepGlobe SegFormer road segmentation pipeline."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

from scripts.evaluate_and_report import generate_pdf_report
from src.error_analysis import (
    aggregate_error_analysis,
    analyze_fragmentation,
    analyze_sample_errors,
    detect_shadow_mask,
    detect_vegetation_mask,
    save_error_analysis_figures,
)
from src.evaluation import evaluate_segmentation
from src.inference import predict_image
from src.preprocessing import preprocess_pair
from src.retrieval import DeepGlobeDataset, PairingError, discover_pairs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_ROOT / "data" / "DeepGlobe_Road" / "train"


class DummySegModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        logits = torch.zeros((b, 2, h // 4, w // 4), dtype=torch.float32)
        logits[:, 1, :, :] = 2.0
        return logits


class PipelineTests(unittest.TestCase):
    def test_preprocessing_preserves_binary_labels(self) -> None:
        img = Image.new("RGB", (64, 64), color=(120, 120, 120))
        mask = Image.new("L", (64, 64), color=0)
        for y in range(20, 40):
            for x in range(10, 50):
                mask.putpixel((x, y), 255)
        x_t, y_t = preprocess_pair(img, mask, size=(32, 32))
        self.assertEqual(tuple(x_t.shape), (3, 32, 32))
        self.assertEqual(tuple(y_t.shape), (32, 32))
        self.assertEqual(y_t.dtype, torch.long)
        self.assertTrue(set(y_t.unique().tolist()).issubset({0, 1}))

    def test_metrics(self) -> None:
        pred = torch.tensor([[[1, 1, 0], [0, 0, 0]]])
        tgt = torch.tensor([[[1, 0, 0], [0, 1, 0]]])
        m = evaluate_segmentation(pred, tgt)
        self.assertAlmostEqual(m["iou"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(m["dice"], 0.5, places=5)

    def test_predict_image_returns_original_size(self) -> None:
        model = DummySegModel()
        img = Image.new("RGB", (80, 60), color=(90, 90, 90))
        mask, prob = predict_image(model, img, size=(64, 64), device=torch.device("cpu"))
        self.assertEqual(tuple(mask.shape), (60, 80))
        self.assertEqual(tuple(prob.shape), (60, 80))
        self.assertTrue(torch.all(mask == 1))

    def test_error_analysis_and_pdf_generation(self) -> None:
        rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
        rgb[:20, :] = [20, 20, 20]  # shadow region
        rgb[40:, :] = [30, 160, 40]  # vegetation occlusion region

        target = np.zeros((64, 64), dtype=bool)
        target[:, 28:34] = True

        pred = np.zeros((64, 64), dtype=bool)
        pred[20:40, 28:34] = True  # misses shadow & vegetation segments
        pred[5:8, 5:8] = True  # tiny FP fragment

        self.assertTrue(detect_shadow_mask(rgb)[:20, :].all())
        self.assertTrue(detect_vegetation_mask(rgb)[40:, :].all())

        frag = analyze_fragmentation(pred, target)
        self.assertGreater(frag["pred_components"], frag["gt_components"])
        self.assertGreater(frag["small_fp_fragment_ratio"], 0.0)

        rec = analyze_sample_errors(rgb, target, pred)
        self.assertGreater(rec["fn_in_shadow_ratio"], 0.2)
        self.assertGreater(rec["fn_in_occlusion_ratio"], 0.2)

        summary = aggregate_error_analysis([rec])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            figs = save_error_analysis_figures(
                [{"sample_id": "demo", "rgb": rgb, "target": target, "prediction": pred, "metrics": rec}],
                summary,
                tmp_path,
            )
            self.assertTrue(figs["error_breakdown"].is_file())
            self.assertTrue(figs["error_analysis_grid"].is_file())

            pdf_path = tmp_path / "test_report.pdf"
            generate_pdf_report(
                pdf_path,
                total_pairs=6226,
                history=[{
                    "epoch": 1,
                    "training_loss": 0.45,
                    "validation_loss": 0.40,
                    "iou": 0.62,
                    "dice": 0.76,
                    "precision": 0.79,
                    "recall": 0.74,
                }],
                error_summary=summary,
                mlflow_run=None,
                figures=figs,
                model_dir=tmp_path,
            )
            self.assertTrue(pdf_path.is_file())
            self.assertGreater(pdf_path.stat().st_size, 5000)

    def test_discover_pairs_rejects_missing_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (8, 8)).save(Path(tmp) / "1_sat.jpg")
            with self.assertRaises(PairingError):
                discover_pairs(tmp, require_masks=True)

    @unittest.skipUnless(TRAIN_DIR.is_dir(), "DeepGlobe local train dataset not present")
    def test_deepglobe_6226_pairs(self) -> None:
        pairs = discover_pairs(TRAIN_DIR, validate=False)
        self.assertEqual(len(pairs), 6226)
        ds = DeepGlobeDataset(TRAIN_DIR, size=(1024, 1024))
        self.assertEqual(len(ds), 6226)
        x, y = ds[0]
        self.assertEqual(tuple(x.shape), (3, 1024, 1024))
        self.assertEqual(tuple(y.shape), (1024, 1024))


if __name__ == "__main__":
    unittest.main()
