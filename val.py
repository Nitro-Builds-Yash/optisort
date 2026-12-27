"""Validate a trained Ultralytics YOLO model on a labeled dataset."""

import argparse
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate OptiSort YOLO weights.")
    parser.add_argument("--model", default="yolov8n.pt", help="Path to YOLO .pt weights.")
    parser.add_argument("--data", default="dataset/data.yaml", help="Path to data.yaml.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size (default: 640).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    metrics = model.val(data=args.data, imgsz=args.imgsz)
    if hasattr(metrics, "box"):
        print(f"mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
