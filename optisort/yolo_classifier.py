"""Ultralytics YOLOv8-cls image classification wrapper."""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image
from ultralytics import YOLO


@dataclass
class ClassificationPrediction:
    """Ranked classification prediction from a YOLOv8-cls model."""

    top_label: str
    top_confidence: float
    ranked: List[Tuple[str, float]]
    inference_ms: float


class OptiSortYoloClassifier:
    """Runs Ultralytics YOLOv8 image classification (e.g., yolov8n-cls.pt)."""

    def __init__(self, model_path: str = "yolov8n-cls.pt") -> None:
        self.model = YOLO(model_path)

    def predict(self, image: Image.Image | np.ndarray, top_k: int = 5) -> ClassificationPrediction:
        """Classify an image and return top-k ranked predictions."""
        results = self.model.predict(source=image, verbose=False)
        if not results or results[0].probs is None:
            return ClassificationPrediction(
                top_label="Unknown",
                top_confidence=0.0,
                ranked=[],
                inference_ms=0.0,
            )

        result = results[0]
        probs = result.probs
        names = result.names

        top5_indices = probs.top5[:top_k]
        top5_confs = probs.top5conf[:top_k].tolist()
        ranked = [
            (str(names.get(int(idx), idx)), float(conf))
            for idx, conf in zip(top5_indices, top5_confs)
        ]

        speed = result.speed or {}
        inference_ms = float(sum(speed.values())) if speed else 0.0

        return ClassificationPrediction(
            top_label=ranked[0][0] if ranked else "Unknown",
            top_confidence=ranked[0][1] if ranked else 0.0,
            ranked=ranked,
            inference_ms=inference_ms,
        )
