"""Grad-CAM / EigenCAM visual explainability powered by jacobgil/pytorch-grad-cam."""

from typing import Dict, List, Optional, Type

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import EigenCAM, GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from optisort.classification.engine import get_transforms

CAM_METHODS: Dict[str, Type] = {
    "GradCAM": GradCAM,
    "GradCAM++": GradCAMPlusPlus,
    "EigenCAM": EigenCAM,
}
SUPPORTED_CAM_METHODS = tuple(CAM_METHODS.keys())


def get_target_layers(model: nn.Module, backbone: str) -> List[nn.Module]:
    """Return the final convolutional target layer(s) for supported PyTorch backbones."""
    name = backbone.lower().strip()
    if name == "resnet34" and hasattr(model, "layer4"):
        return [model.layer4[-1]]
    if name in ("mobilenet_v3", "efficientnet_b0") and hasattr(model, "features"):
        return [model.features[-1]]
    raise ValueError(f"Could not resolve target CAM layer for backbone '{backbone}'.")


def generate_cam_overlay(
    model: nn.Module,
    backbone: str,
    image: Image.Image,
    device: torch.device,
    method: str = "GradCAM",
    target_class: Optional[int] = None,
    img_size: int = 224,
) -> Image.Image:
    """Compute a Class Activation Map (CAM) heatmap overlaid on the input image."""
    cam_cls = CAM_METHODS.get(method)
    if cam_cls is None:
        raise ValueError(
            f"Unsupported CAM method '{method}'. Choose from: {', '.join(SUPPORTED_CAM_METHODS)}"
        )

    model.eval()
    target_layers = get_target_layers(model, backbone)
    rgb_pil = image.convert("RGB")
    orig_w, orig_h = rgb_pil.size

    transform = get_transforms(img_size)["val"]
    input_tensor = transform(rgb_pil).unsqueeze(0).to(device)

    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None
    with cam_cls(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    resized_cam = cv2.resize(grayscale_cam, (orig_w, orig_h))
    rgb_float = np.asarray(rgb_pil, dtype=np.float32) / 255.0
    visualization = show_cam_on_image(rgb_float, resized_cam, use_rgb=True)
    return Image.fromarray(visualization)
