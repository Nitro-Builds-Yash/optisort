"""Ultralytics YOLOv8 inference, ByteTrack tracking, and annotation wrapper for OptiSort."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator

from optisort.categories import classify_label, get_category_color_bgr
from optisort.classification.engine import predict_pil_image


@dataclass
class Detection:
    """Single detected (and optionally tracked) item."""

    raw_label: str
    category: str
    confidence: float
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    track_id: Optional[int] = None


@dataclass
class DetectionResult:
    """Aggregated detection output for a single frame or image."""

    annotated_bgr: np.ndarray
    detections: List[Detection] = field(default_factory=list)
    inference_ms: float = 0.0

    @property
    def category_counts(self) -> Dict[str, int]:
        """Return item counts grouped by material category."""
        return dict(Counter(d.category for d in self.detections))


class OptiSortDetector:
    """Runs Ultralytics YOLOv8 detection/tracking and groups items into sorting categories."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.35,
        use_category_mapping: bool = True,
        classifier: Optional[nn.Module] = None,
        class_indices: Optional[Dict[int, str]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.use_category_mapping = use_category_mapping
        self.classifier = classifier
        self.class_indices = class_indices or {}
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def predict(
        self,
        image_bgr: np.ndarray,
        track: bool = False,
        tracker: str = "bytetrack.yaml",
    ) -> DetectionResult:
        """Run detection (or ByteTrack tracking) on a BGR image and return annotated result."""
        if track:
            results = self.model.track(
                source=image_bgr,
                conf=self.confidence,
                persist=True,
                tracker=tracker,
                verbose=False,
            )
        else:
            results = self.model.predict(
                source=image_bgr,
                conf=self.confidence,
                verbose=False,
            )

        annotated = image_bgr.copy()
        detections: List[Detection] = []

        if not results:
            return DetectionResult(annotated_bgr=annotated, detections=detections)

        result = results[0]
        names = result.names
        speed = result.speed or {}
        inference_ms = float(sum(speed.values())) if speed else 0.0

        annotator = Annotator(annotated, line_width=2, example=str(names))
        has_ids = result.boxes.id is not None

        for idx, box in enumerate(result.boxes):
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            raw_label = str(names.get(cls_id, cls_id))
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            track_id = int(result.boxes.id[idx].item()) if has_ids else None

            if self.classifier is not None and self.class_indices:
                crop_bgr = image_bgr[max(y1, 0):max(y2, 1), max(x1, 0):max(x2, 1)]
                if crop_bgr.size > 0:
                    crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
                    top_label, top_prob = predict_pil_image(
                        self.classifier, crop_pil, self.class_indices, self.device
                    )[0]
                    category = top_label
                    conf = top_prob
                else:
                    category = classify_label(raw_label, self.use_category_mapping)
            else:
                category = classify_label(raw_label, self.use_category_mapping)

            detections.append(
                Detection(
                    raw_label=raw_label,
                    category=category,
                    confidence=conf,
                    box=(x1, y1, x2, y2),
                    track_id=track_id,
                )
            )

            label_text = self._format_label(category, raw_label, conf, track_id)
            color = get_category_color_bgr(category)
            annotator.box_label([x1, y1, x2, y2], label_text, color=color)

        return DetectionResult(
            annotated_bgr=annotator.result(),
            detections=detections,
            inference_ms=inference_ms,
        )

    @staticmethod
    def _format_label(
        category: str,
        raw_label: str,
        confidence: float,
        track_id: Optional[int],
    ) -> str:
        """Format clean bounding-box label with optional track ID."""
        prefix = f"#{track_id} " if track_id is not None else ""
        if category.lower() == raw_label.lower():
            return f"{prefix}{category} {confidence:.0%}"
        return f"{prefix}{category} ({raw_label}) {confidence:.0%}"
