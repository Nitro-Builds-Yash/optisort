"""OptiSort package for recyclable material detection, tracking, and classification."""

from optisort.categories import CATEGORY_COLORS_BGR, classify_label
from optisort.detector import DetectionResult, OptiSortDetector
from optisort.explainability import SUPPORTED_CAM_METHODS, generate_cam_overlay
from optisort.yolo_classifier import ClassificationPrediction, OptiSortYoloClassifier

__all__ = [
    "CATEGORY_COLORS_BGR",
    "ClassificationPrediction",
    "DetectionResult",
    "OptiSortDetector",
    "OptiSortYoloClassifier",
    "SUPPORTED_CAM_METHODS",
    "classify_label",
    "generate_cam_overlay",
]
