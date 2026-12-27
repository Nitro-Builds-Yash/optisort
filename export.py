"""Export Ultralytics YOLO detection or classification weights to ONNX, TorchScript, etc."""

import argparse
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export OptiSort YOLO weights for deployment.")
    parser.add_argument("--model", default="yolov8n.pt", help="Path to YOLO .pt weights.")
    parser.add_argument(
        "--format",
        default="onnx",
        choices=("onnx", "torchscript", "openvino", "engine"),
        help="Target export format (default: onnx).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640).")
    parser.add_argument("--half", action="store_true", help="Export in FP16 half-precision (GPU/ONNX).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    exported_path = model.export(format=args.format, imgsz=args.imgsz, half=args.half)
    print(f"Exported model saved to: {exported_path}")


if __name__ == "__main__":
    main()
