"""PyTorch classification backbone factory (ResNet, MobileNetV3, EfficientNet)."""

import torch.nn as nn
from torchvision import models

SUPPORTED_BACKBONES = ("resnet34", "mobilenet_v3", "efficientnet_b0")


def build_classifier(
    backbone: str = "resnet34",
    num_classes: int = 5,
    pretrained: bool = True,
) -> nn.Module:
    """Build a PyTorch image classifier with a custom head for ``num_classes``.

    Args:
        backbone: One of ``resnet34``, ``mobilenet_v3``, or ``efficientnet_b0``.
        num_classes: Number of target material classes.
        pretrained: Whether to load ImageNet pretrained weights.
    """
    name = backbone.lower().strip()

    if name == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if name == "mobilenet_v3":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unsupported backbone '{backbone}'. Choose from: {', '.join(SUPPORTED_BACKBONES)}"
    )
