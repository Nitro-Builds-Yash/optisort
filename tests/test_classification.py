"""Unit tests for OptiSort PyTorch classification pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from optisort.classification.dataset import WasteClassificationDataset, read_split_data
from optisort.classification.engine import get_transforms, load_class_indices, predict_pil_image
from optisort.classification.model import SUPPORTED_BACKBONES, build_classifier


class TestClassificationPipeline(unittest.TestCase):
    def test_supported_backbones_forward_pass(self) -> None:
        dummy = torch.randn(2, 3, 224, 224)
        for backbone in SUPPORTED_BACKBONES:
            model = build_classifier(backbone=backbone, num_classes=5, pretrained=False)
            out = model(dummy)
            self.assertEqual(out.shape, (2, 5))

    def test_read_split_data_and_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "waste_data"
            for cls_name in ("Plastic", "Glass"):
                cls_dir = root / cls_name
                cls_dir.mkdir(parents=True)
                for i in range(4):
                    Image.new("RGB", (32, 32), color=(i * 40, 100, 150)).save(cls_dir / f"{i}.jpg")

            indices_file = Path(tmp) / "class_indices.json"
            tr_imgs, tr_lbls, val_imgs, val_lbls = read_split_data(
                root=str(root),
                val_rate=0.25,
                indices_path=str(indices_file),
            )
            self.assertTrue(indices_file.is_file())
            self.assertEqual(json.loads(indices_file.read_text(encoding="utf-8")), {"0": "Glass", "1": "Plastic"})
            self.assertEqual(len(tr_imgs) + len(val_imgs), 8)

            ds = WasteClassificationDataset(tr_imgs, tr_lbls, transform=get_transforms(224)["train"])
            img_tensor, label = ds[0]
            self.assertEqual(img_tensor.shape, (3, 224, 224))
            self.assertIn(label, (0, 1))

    def test_predict_pil_image_returns_sorted_probabilities(self) -> None:
        model = build_classifier(backbone="mobilenet_v3", num_classes=3, pretrained=False)
        indices = {0: "Glass", 1: "Metal", 2: "Plastic"}
        img = Image.new("RGB", (64, 64), color=(120, 180, 90))
        ranked = predict_pil_image(model, img, indices, torch.device("cpu"))
        self.assertEqual(len(ranked), 3)
        self.assertAlmostEqual(sum(p for _, p in ranked), 1.0, places=4)
        self.assertGreaterEqual(ranked[0][1], ranked[1][1])

    def test_load_default_class_indices(self) -> None:
        indices = load_class_indices("class_indices.json")
        self.assertEqual(indices[0], "Plastic")
        self.assertEqual(len(indices), 5)


if __name__ == "__main__":
    unittest.main()
