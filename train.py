"""Fine-tune YOLOv8 on a custom recyclables dataset."""

import argparse
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OptiSort on a custom YOLO dataset.")
    parser.add_argument("--data", default="dataset/data.yaml", help="Path to data.yaml.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO model weights.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="runs/optisort_train",
        name="exp",
    )


if __name__ == "__main__":
    main()
