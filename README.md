<div align="center">
  <h1>♻️ OptiSort</h1>
  <p>
    <strong>Real-time recyclable material detection, ByteTrack object tracking, and classification powered by Ultralytics YOLOv8 &amp; PyTorch.</strong>
  </p>

  <p>
    <a href="https://github.com/Nitro-Builds-Yash/optisort/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/release-v0.3.0-0ea5e9?style=for-the-badge" alt="Release v0.3.0"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-0052cc?style=for-the-badge" alt="Ultralytics YOLOv8">
    <img src="https://img.shields.io/badge/PyTorch-Classification-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/UI-Streamlit-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  </p>

  <p>
    <a href="#-quickstart">Quickstart</a> •
    <a href="#-supported-tasks">Tasks</a> •
    <a href="#-optisort-studio-web-ui">OptiSort Studio UI</a> •
    <a href="#-cli-usage">CLI</a> •
    <a href="#-python-sdk">Python SDK</a>
  </p>
</div>

---

## ✨ Highlights

- **Unified Vision Pipeline:** Supports **Object Detection** (`yolov8n.pt`), **ByteTrack Tracking** (`#1`, `#2` persistent IDs), **YOLOv8-cls Classification** (`yolov8n-cls.pt`), and **PyTorch Transfer Learning** (`ResNet34`, `MobileNetV3`, `EfficientNetB0`).
- **Two-Stage Crop Classification:** Optionally classify each YOLO bounding-box crop with a custom-trained `.pth` PyTorch model.
- **OptiSort Studio (`app.py`):** Multi-tab Streamlit interface with category filtering, side-by-side comparison, bar-chart analytics, batch image processing, and downloadable PNG / JSON / CSV reports.
- **Production Ready:** Built-in dataset validation (`val`) and model export (`onnx`, `torchscript`, `openvino`, `engine`).

---

## 🚀 Supported Tasks

| Task | Model / Backbone | Command | Output |
| :--- | :--- | :--- | :--- |
| **Detect** | `yolov8n.pt` | `optisort predict --source img.jpg` | Bounding boxes + material categories (`Plastic`, `Glass`, `Metal`, `Paper`, `Organic`, `Other`) |
| **Track** | `yolov8n.pt` + `bytetrack.yaml` | `optisort track --source 0` | Persistent track IDs + unique item count on live video |
| **Classify (YOLO)** | `yolov8n-cls.pt` | `optisort classify --source img.jpg` | Top-5 class probabilities + latency |
| **Classify (PyTorch)** | `resnet34` / `mobilenet_v3` / `efficientnet_b0` | `python predict_classifier.py ...` | Custom-trained material class probabilities |
| **Validate** | `yolov8n.pt` | `optisort val --data dataset/data.yaml` | `mAP50` and `mAP50-95` metrics |
| **Export** | `yolov8n.pt` | `optisort export --format onnx` | Deployable ONNX / TorchScript / OpenVINO model |

---

## 📦 Quickstart

### Option A: Install from GitHub Release (`v0.3.0`)
```powershell
pip install https://github.com/Nitro-Builds-Yash/optisort/releases/download/v0.3.0/optisort-0.3.0-py3-none-any.whl
```

### Option B: Local Development Setup
```powershell
git clone https://github.com/Nitro-Builds-Yash/optisort.git
cd optisort
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

---

## 🖥️ OptiSort Studio (Web UI)

Launch the interactive Streamlit workspace:
```powershell
streamlit run app.py
```

- **🔍 Single Image / Camera:** Upload an image or take a snapshot, filter categories, compare original vs. annotated output, and download annotated PNGs or JSON reports.
- **📦 Batch Processing:** Upload multiple images at once, track progress, inspect aggregated category charts, and export a CSV report.
- **⚙️ Pipeline & CLI Info:** Quick-reference commands right inside the app.

---

## 🛠️ CLI Usage

```powershell
# Detect objects in an image and save annotated output
optisort predict --source path/to/image.jpg --save

# Live webcam with ByteTrack object tracking
optisort track --source 0

# Two-stage detection + custom PyTorch crop classifier
optisort predict --source path/to/image.jpg --classifier-weights runs/classifier/best_resnet34.pth

# Train custom YOLO detector
optisort train --model yolov8n.pt --data dataset/data.yaml --epochs 50

# Train custom PyTorch classifier on folder-per-class images
python train_classifier.py --data-path path/to/data --backbone resnet34 --epochs 15

# Validate & export to ONNX
optisort val --model yolov8n.pt --data dataset/data.yaml
optisort export --model yolov8n.pt --format onnx
```

---

## 🐍 Python SDK

```python
import cv2
from optisort import OptiSortDetector, OptiSortYoloClassifier

# Object Detection + Material Grouping
detector = OptiSortDetector("yolov8n.pt", confidence=0.35)
result = detector.predict(cv2.imread("bottle.jpg"), track=False)
print(result.category_counts, f"{result.inference_ms:.1f} ms")

# Ultralytics YOLOv8-cls Classification
classifier = OptiSortYoloClassifier("yolov8n-cls.pt")
pred = classifier.predict(cv2.imread("bottle.jpg"))
print(pred.top_label, f"{pred.top_confidence:.2%}")
```

---

<details>
<summary><strong>📁 Project Structure (Click to expand)</strong></summary>

```text
optisort/
├── optisort/
│   ├── __init__.py
│   ├── cfg/default.yaml          # Ultralytics-style default task/mode config
│   ├── cli.py                    # Unified `optisort` CLI
│   ├── categories.py             # Material category mapping & BGR colors
│   ├── detector.py               # YOLOv8 detection, ByteTrack tracking & Annotator
│   ├── runner.py                 # Image & webcam runners + two-stage builder
│   ├── yolo_classifier.py        # Ultralytics YOLOv8-cls wrapper
│   └── classification/           # PyTorch transfer-learning pipeline
├── dataset/data.yaml             # Custom YOLO dataset template
├── tests/                        # Unit tests (`python -m unittest discover -s tests`)
├── app.py                        # OptiSort Studio (Streamlit Web UI)
├── detect.py                     # Standalone detection/tracking CLI
├── val.py                        # Standalone YOLO validation CLI
├── export.py                     # Standalone model export CLI
├── train.py                      # YOLO training CLI
├── train_classifier.py           # PyTorch classifier training CLI
├── predict_classifier.py         # PyTorch classifier inference CLI
├── pyproject.toml
└── requirements.txt
```

</details>
