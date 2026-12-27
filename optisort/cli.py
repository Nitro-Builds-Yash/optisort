"""Unified Ultralytics-style CLI entrypoint for OptiSort (predict, track, classify, train, val, export)."""

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml
from PIL import Image
from ultralytics import YOLO

from optisort.classification.model import SUPPORTED_BACKBONES
from optisort.runner import build_detector_from_options, run_image, run_webcam
from optisort.yolo_classifier import OptiSortYoloClassifier


def load_default_cfg(cfg_path: str = "optisort/cfg/default.yaml") -> Dict[str, Any]:
    """Load default YAML configuration."""
    path = Path(cfg_path)
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def parse_args() -> argparse.Namespace:
    defaults = load_default_cfg()
    parser = argparse.ArgumentParser(
        prog="optisort",
        description="OptiSort CLI (Ultralytics-style): predict, track, classify, train, val, or export.",
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default=defaults.get("mode", "predict"),
        choices=("predict", "track", "classify", "train", "val", "export"),
        help="Execution mode (default: predict).",
    )
    parser.add_argument("--model", default=defaults.get("model", "yolov8n.pt"), help="Model weights path.")
    parser.add_argument("--source", default=str(defaults.get("source", "0")), help="Image path or webcam index.")
    parser.add_argument("--conf", type=float, default=float(defaults.get("conf", 0.35)), help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=int(defaults.get("imgsz", 640)), help="Image size.")
    parser.add_argument("--tracker", default=defaults.get("tracker", "bytetrack.yaml"), help="Tracker config.")
    parser.add_argument("--data", default="dataset/data.yaml", help="Dataset YAML/folder for train/val.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--format", default=defaults.get("format", "onnx"), help="Export format.")
    parser.add_argument("--save", action="store_true", help="Save annotated outputs.")
    parser.add_argument("--classifier-weights", default=None, help="Optional PyTorch .pth crop classifier weights.")
    parser.add_argument(
        "--classifier-backbone",
        default="resnet34",
        choices=SUPPORTED_BACKBONES,
        help="Backbone for two-stage crop classifier.",
    )
    parser.add_argument("--indices", default="class_indices.json", help="Path to class_indices.json.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode in ("predict", "track"):
        detector = build_detector_from_options(
            model_path=args.model,
            confidence=args.conf,
            classifier_weights=args.classifier_weights,
            classifier_backbone=args.classifier_backbone,
            indices_path=args.indices,
        )
        is_track = args.mode == "track"
        if args.source.isdigit():
            run_webcam(detector, int(args.source), track=is_track)
        else:
            run_image(detector, Path(args.source), save=args.save)
        return

    if args.mode == "classify":
        cls_model = OptiSortYoloClassifier(model_path=args.model if "cls" in args.model else "yolov8n-cls.pt")
        pred = cls_model.predict(Image.open(args.source).convert("RGB"))
        print(f"Top prediction: {pred.top_label} ({pred.top_confidence:.2%}) [{pred.inference_ms:.1f} ms]")
        for label, prob in pred.ranked:
            print(f"  - {label}: {prob:.2%}")
        return

    if args.mode == "train":
        model = YOLO(args.model)
        model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz)
        return

    if args.mode == "val":
        model = YOLO(args.model)
        metrics = model.val(data=args.data, imgsz=args.imgsz)
        if hasattr(metrics, "box"):
            print(f"mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
        return

    if args.mode == "export":
        model = YOLO(args.model)
        out = model.export(format=args.format, imgsz=args.imgsz)
        print(f"Exported model saved to: {out}")


if __name__ == "__main__":
    main()
