# OptiSort

**OptiSort** is a unified computer vision pipeline for real-time recyclable material **detection**, **ByteTrack object tracking**, **image classification**, and **model export**, built on **Ultralytics YOLOv8** (`ultralytics/ultralytics`).

## Supported Tasks

| Task | Model | Description |
| :--- | :--- | :--- |
| **Detect** | `yolov8n.pt` | Bounding-box detection + material sorting (`Plastic`, `Glass`, `Metal`, `Paper`, `Organic`, `Other`) |
| **Track** | `yolov8n.pt` + `bytetrack.yaml` | Persistent track IDs (`#1`, `#2`, ...) across webcam/video frames with unique-item counting |
| **Classify (YOLO)** | `yolov8n-cls.pt` | Ultralytics native top-k image classification |
| **Classify (PyTorch)** | `resnet34` / `mobilenet_v3` / `efficientnet_b0` | Transfer-learning classifier for custom folder-per-class datasets |
| **Export** | `onnx` / `torchscript` / `openvino` | Production model export via Ultralytics |

## Quickstart

### Installation
```powershell
cd C:\Users\yashw\.gemini\antigravity\scratch\optisort
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

### Unified CLI (Ultralytics-style)
```powershell
# Detect on an image
optisort predict --source path/to/image.jpg --save

# Live webcam with ByteTrack tracking
optisort track --source 0

# Classify an image with YOLOv8-cls
optisort classify --model yolov8n-cls.pt --source path/to/image.jpg

# Train custom YOLO weights
optisort train --model yolov8n.pt --data dataset/data.yaml --epochs 50

# Export to ONNX
optisort export --model yolov8n.pt --format onnx
```

### Python SDK
```python
import cv2
from optisort import OptiSortDetector, OptiSortYoloClassifier

detector = OptiSortDetector("yolov8n.pt", confidence=0.35)
result = detector.predict(cv2.imread("bottle.jpg"), track=False)
print(result.category_counts, f"{result.inference_ms:.1f} ms")
```

### Streamlit Web Demo
```powershell
streamlit run app.py
```

## Project Structure
```text
optisort/
├── optisort/
│   ├── __init__.py
│   ├── cfg/default.yaml          # Ultralytics-style default task/mode config
│   ├── cli.py                    # Unified `optisort` CLI (predict, track, classify, train, export)
│   ├── categories.py             # Material category mapping & BGR colors
│   ├── detector.py               # YOLOv8 detection, ByteTrack tracking & Annotator rendering
│   ├── yolo_classifier.py        # Ultralytics YOLOv8-cls wrapper
│   └── classification/           # PyTorch transfer-learning pipeline (ResNet/MobileNet/EfficientNet)
├── dataset/data.yaml             # Custom YOLO dataset config
├── tests/                        # Unit tests
├── app.py                        # Streamlit web UI
├── detect.py                     # Standalone detection/tracking CLI
├── export.py                     # Standalone model export CLI
├── train.py                      # YOLO training CLI
├── train_classifier.py           # PyTorch classifier training CLI
├── predict_classifier.py         # PyTorch classifier inference CLI
├── pyproject.toml
└── requirements.txt
```
