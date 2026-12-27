"""Dataset splitting and PyTorch Dataset utilities for waste image classification."""

import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_split_data(
    root: str,
    val_rate: float = 0.2,
    indices_path: str = "class_indices.json",
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """Scan a folder-per-class dataset and split into train/val lists.

    Also writes ``class_indices.json`` mapping class index -> class name,
    following the convention in WZMIAOMIAO/deep-learning-for-image-processing.
    """
    root_dir = Path(root)
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root_dir}")

    classes = sorted(p.name for p in root_dir.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f"No class subdirectories found in {root_dir}")

    class_to_idx: Dict[str, int] = {name: idx for idx, name in enumerate(classes)}
    idx_to_class: Dict[str, str] = {str(idx): name for idx, name in enumerate(classes)}
    Path(indices_path).write_text(json.dumps(idx_to_class, indent=2), encoding="utf-8")

    rng = random.Random(seed)
    train_images, train_labels = [], []
    val_images, val_labels = [], []

    for cls_name in classes:
        cls_dir = root_dir / cls_name
        images = sorted(
            str(p) for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            continue

        val_count = max(1, int(len(images) * val_rate)) if len(images) > 1 else 0
        val_set = set(rng.sample(images, k=val_count))

        cls_idx = class_to_idx[cls_name]
        for img_path in images:
            if img_path in val_set:
                val_images.append(img_path)
                val_labels.append(cls_idx)
            else:
                train_images.append(img_path)
                train_labels.append(cls_idx)

    return train_images, train_labels, val_images, val_labels


class WasteClassificationDataset(Dataset):
    """Custom PyTorch Dataset for image classification."""

    def __init__(
        self,
        images_path: List[str],
        images_class: List[int],
        transform: Optional[Callable] = None,
    ) -> None:
        if len(images_path) != len(images_class):
            raise ValueError("images_path and images_class must have the same length.")
        self.images_path = images_path
        self.images_class = images_class
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images_path)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.images_path[idx]).convert("RGB")
        label = self.images_class[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    @staticmethod
    def collate_fn(batch: List[Tuple[torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        images, labels = zip(*batch)
        return torch.stack(images, dim=0), torch.as_tensor(labels, dtype=torch.int64)
