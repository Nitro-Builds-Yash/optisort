"""Training, evaluation, and inference helpers for PyTorch image classification."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(img_size: int = 224) -> Dict[str, transforms.Compose]:
    """Return standard train and val/inference transforms."""
    return {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
        "val": transforms.Compose([
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
    }


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Train for one epoch and return (mean_loss, accuracy)."""
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0
    return total_loss / total_samples, correct / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on validation set and return (mean_loss, accuracy)."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = loss_fn(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0
    return total_loss / total_samples, correct / total_samples


def load_class_indices(indices_path: str = "class_indices.json") -> Dict[int, str]:
    """Load class index -> label mapping from JSON."""
    raw = json.loads(Path(indices_path).read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in raw.items()}


@torch.no_grad()
def predict_pil_image(
    model: nn.Module,
    image: Image.Image,
    class_indices: Dict[int, str],
    device: torch.device,
    img_size: int = 224,
) -> List[Tuple[str, float]]:
    """Classify a PIL image and return sorted (label, probability) pairs."""
    model.eval()
    transform = get_transforms(img_size)["val"]
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    ranked = [
        (class_indices.get(idx, str(idx)), float(prob))
        for idx, prob in enumerate(probs)
    ]
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked
