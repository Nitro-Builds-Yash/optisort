"""CLI and live webcam runner for OptiSort."""

import argparse
from pathlib import Path

from optisort.classification.model import SUPPORTED_BACKBONES
from optisort.runner import build_detector_from_options, run_image, run_webcam


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OptiSort: Detect and classify recyclable items from an image or webcam."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Image path or webcam index (default: 0 for primary webcam).",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Path to YOLO weights (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold (default: 0.35).",
    )
    parser.add_argument(
        "--no-mapping",
        action="store_true",
        help="Use model class names directly instead of COCO-to-material mapping.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save annotated output image to runs/optisort/.",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Enable ByteTrack object tracking on webcam/video streams.",
    )
    parser.add_argument(
        "--classifier-weights",
        default=None,
        help="Optional PyTorch .pth weights for two-stage crop classification.",
    )
    parser.add_argument(
        "--classifier-backbone",
        default="resnet34",
        choices=SUPPORTED_BACKBONES,
        help="Backbone for two-stage crop classifier (default: resnet34).",
    )
    parser.add_argument(
        "--indices",
        default="class_indices.json",
        help="Path to class_indices.json for two-stage crop classification.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = build_detector_from_options(
        model_path=args.model,
        confidence=args.conf,
        use_category_mapping=not args.no_mapping,
        classifier_weights=args.classifier_weights,
        classifier_backbone=args.classifier_backbone,
        indices_path=args.indices,
    )

    if args.source.isdigit():
        run_webcam(detector, int(args.source), track=args.track)
    else:
        run_image(detector, Path(args.source), save=args.save)


if __name__ == "__main__":
    main()
