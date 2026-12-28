"""Unit tests for OptiSort Grad-CAM / EigenCAM explainability."""

import unittest

import torch
from PIL import Image

from optisort.classification.model import SUPPORTED_BACKBONES, build_classifier
from optisort.explainability import SUPPORTED_CAM_METHODS, generate_cam_overlay, get_target_layers


class TestExplainability(unittest.TestCase):
    def test_target_layer_resolution_for_all_backbones(self) -> None:
        for backbone in SUPPORTED_BACKBONES:
            model = build_classifier(backbone=backbone, num_classes=5, pretrained=False)
            layers = get_target_layers(model, backbone)
            self.assertEqual(len(layers), 1)

    def test_generate_cam_overlay_returns_same_size_rgb_image(self) -> None:
        model = build_classifier(backbone="mobilenet_v3", num_classes=5, pretrained=False)
        img = Image.new("RGB", (160, 120), color=(90, 140, 200))
        for method in SUPPORTED_CAM_METHODS:
            overlay = generate_cam_overlay(
                model=model,
                backbone="mobilenet_v3",
                image=img,
                device=torch.device("cpu"),
                method=method,
            )
            self.assertEqual(overlay.mode, "RGB")
            self.assertEqual(overlay.size, (160, 120))


if __name__ == "__main__":
    unittest.main()
