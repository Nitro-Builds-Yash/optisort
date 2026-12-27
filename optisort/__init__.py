"""OptiSort package for recyclable material detection, tracking, and classification."""

from optisort.categories import CATEGORY_COLORS_BGR, classify_label
from optisort.detector import DetectionResult, OptiSortDetector
from optisort.yolo_classifier import ClassificationPrediction, OptiSortYoloClassifier

__all__ = [
    "CATEGORY_COLORS_BGR",
    "ClassificationPrediction",
    "DetectionResult",
    "OptiSortDetector",
    "OptiSortYoloClassifier",
    "classify_label",
]
