"""Classify a single image using a trained OptiSort PyTorch classifier."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from optisort.classification.engine import load_class_indices, predict_pil_image
from optisort.classification.model import SUPPORTED_BACKBONES, build_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OptiSort PyTorch image classification on an image.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--weights", required=True, help="Path to trained .pth weights.")
    parser.add_argument(
        "--backbone",
        default="resnet34",
        choices=SUPPORTED_BACKBONES,
        help="Model backbone matching the weights (default: resnet34).",
    )
    parser.add_argument("--indices", default="class_indices.json", help="Path to class_indices.json.")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size (default: 224).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_indices = load_class_indices(args.indices)

    model = build_classifier(
        backbone=args.backbone,
        num_classes=len(class_indices),
        pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))

    image = Image.open(Path(args.image))
    ranked = predict_pil_image(model, image, class_indices, device, img_size=args.img_size)

    print(f"Top prediction: {ranked[0][0]} ({ranked[0][1]:.2%})")
    for label, prob in ranked:
        print(f"  - {label}: {prob:.2%}")


if __name__ == "__main__":
    main()
