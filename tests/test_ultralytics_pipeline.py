"""Unit tests for Ultralytics-style OptiSort components (tracking labels, config, classifier)."""

import unittest

from optisort.cli import load_default_cfg
from optisort.detector import Detection, DetectionResult, OptiSortDetector
from optisort.yolo_classifier import ClassificationPrediction
import numpy as np


class TestUltralyticsPipeline(unittest.TestCase):
    def test_format_label_with_and_without_track_id(self) -> None:
        self.assertEqual(
            OptiSortDetector._format_label("Plastic", "bottle", 0.92, track_id=7),
            "#7 Plastic (bottle) 92%",
        )
        self.assertEqual(
            OptiSortDetector._format_label("Plastic", "plastic", 0.85, track_id=None),
            "Plastic 85%",
        )

    def test_detection_result_counts_and_latency(self) -> None:
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        dets = [
            Detection("bottle", "Plastic", 0.9, (0, 0, 10, 10), track_id=1),
            Detection("cup", "Plastic", 0.8, (12, 12, 20, 20), track_id=2),
            Detection("apple", "Organic", 0.7, (2, 2, 8, 8), track_id=3),
        ]
        res = DetectionResult(annotated_bgr=frame, detections=dets, inference_ms=14.5)
        self.assertEqual(res.category_counts, {"Plastic": 2, "Organic": 1})
        self.assertAlmostEqual(res.inference_ms, 14.5)

    def test_default_yaml_config_loads(self) -> None:
        cfg = load_default_cfg("optisort/cfg/default.yaml")
        self.assertEqual(cfg.get("task"), "detect")
        self.assertEqual(cfg.get("tracker"), "bytetrack.yaml")
        self.assertEqual(cfg.get("format"), "onnx")

    def test_classification_prediction_dataclass(self) -> None:
        pred = ClassificationPrediction(
            top_label="Plastic",
            top_confidence=0.91,
            ranked=[("Plastic", 0.91), ("Glass", 0.09)],
            inference_ms=8.2,
        )
        self.assertEqual(pred.top_label, "Plastic")
        self.assertEqual(len(pred.ranked), 2)


if __name__ == "__main__":
    unittest.main()
