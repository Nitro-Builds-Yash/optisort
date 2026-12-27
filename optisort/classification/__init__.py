"""PyTorch classification pipeline inspired by WZMIAOMIAO/deep-learning-for-image-processing."""

from optisort.classification.dataset import WasteClassificationDataset, read_split_data
from optisort.classification.model import SUPPORTED_BACKBONES, build_classifier

__all__ = [
    "SUPPORTED_BACKBONES",
    "WasteClassificationDataset",
    "build_classifier",
    "read_split_data",
]
