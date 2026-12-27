<div align="center">
  <h1>♻️ OPTISORT STUDIO</h1>
  <p>
    <strong>Hybrid Computer Vision Workspace — Real-Time Material Detection, ByteTrack Tracking &amp; Two-Stage Classification</strong>
  </p>

  <p>
    <a href="https://github.com/Nitro-Builds-Yash/optisort/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/RELEASE-v0.3.0-10b981?style=for-the-badge&labelColor=0d1117" alt="Release v0.3.0"></a>
    <a href="https://github.com/Nitro-Builds-Yash/optisort/actions"><img src="https://img.shields.io/badge/CI-PASSING-22c55e?style=for-the-badge&labelColor=0d1117" alt="CI"></a>
    <img src="https://img.shields.io/badge/PYTHON-3.10%2B-8b5cf6?style=for-the-badge&labelColor=0d1117&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/YOLOv8-ULTRALYTICS-06b6d4?style=for-the-badge&labelColor=0d1117" alt="YOLOv8">
    <img src="https://img.shields.io/badge/PYTORCH-2.x-f59e0b?style=for-the-badge&labelColor=0d1117&logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/ONNX-EXPORT-ec4899?style=for-the-badge&labelColor=0d1117&logo=onnx&logoColor=white" alt="ONNX">
    <img src="https://img.shields.io/badge/DOCKER-READY-10b981?style=for-the-badge&labelColor=0d1117&logo=docker&logoColor=white" alt="Docker">
  </p>

  <p>
    <a href="#-optisort-studio-preview">Screenshots</a> •
    <a href="#-system-workflow">Workflow</a> •
    <a href="#-material-color-palette">Categories</a> •
    <a href="#-pipeline-capabilities">Capabilities</a> •
    <a href="#-quickstart">Quickstart</a>
  </p>
</div>

---

## 📸 OptiSort Studio Preview

<div align="center">
  <img src="assets/screenshots/optisort_studio_overview.png" alt="OptiSort Studio — Hybrid Emerald-Violet UI & Gamified XP HUD" width="100%" />
  <p><em>OptiSort Studio — Hybrid Emerald + Electric Violet workspace with an easy 3-step sorting workflow, gamified Operator XP &amp; Rank HUD, Model Zoo chart, and material color legend.</em></p>
</div>

| Tab | Purpose | Interactive Elements |
| :--- | :--- | :--- |
| **🏠 How It Works & Model Zoo** | Guided onboarding & benchmarks | **3-Step Sorting Workflow** (`Input` → `Detect & Sort` → `Score & Export`), **Operator XP/Rank HUD** (`Rookie Sorter` → `Eco Specialist` → `Vision Master`), **Altair Model Zoo chart**, `CLI` / `Python SDK` / `Docker` tabs |
| **🎯 Live Detection & Crops** | Single image & camera inference | **Built-in Test Card** toggle, `st.status` XP telemetry, side-by-side comparison, Altair category & confidence-threshold charts, **detected object crop thumbnails**, PNG & JSON export |
| **📦 Batch Analytics** | Multi-image sorting telemetry | Progress-tracked batch inference, aggregated Altair bar chart, interactive table, CSV export, annotated gallery |

---

## ⚡ System Workflow

```mermaid
flowchart LR
    A["📷 Input Stream<br/>Image · Batch · Webcam"] --> B["🎯 YOLOv8n Detector<br/>Boxes + Latency"]
    B --> C{"🔍 Mode?"}
    C -- "Live Video" --> D["🛰️ ByteTrack<br/>Persistent #IDs"]
    C -- "Single / Batch" --> E["✂️ Crop Extractor<br/>ROI Thumbnails"]
    D --> F["♻️ Material Mapper<br/>6 Color Categories"]
    E --> G["🧠 Two-Stage PyTorch<br/>ResNet34 · MobileNetV3 · EfficientNet"]
    F --> H["📊 OptiSort Studio & Export<br/>Altair Charts · JSON/CSV · ONNX"]
    G --> H

    style A fill:#0f172a,stroke:#00d4ff,stroke-width:2px,color:#f8fafc
    style B fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#f8fafc
    style C fill:#111827,stroke:#f59e0b,stroke-width:2px,color:#fef3c7
    style D fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#ecfdf5
    style E fill:#3b0764,stroke:#c084fc,stroke-width:2px,color:#faf5ff
    style F fill:#0c4a6e,stroke:#38bdf8,stroke-width:2px,color:#f0f9ff
    style G fill:#450a0a,stroke:#f87171,stroke-width:2px,color:#fef2f2
    style H fill:#052e16,stroke:#22c55e,stroke-width:2px,color:#f0fdf4
```

---

## 🎨 Material Color Palette

<div align="center">
  <img src="https://img.shields.io/badge/PLASTIC-00a5ff?style=for-the-badge" alt="Plastic" />
  <img src="https://img.shields.io/badge/GLASS-32c8b4?style=for-the-badge" alt="Glass" />
  <img src="https://img.shields.io/badge/METAL-b4b4b4?style=for-the-badge" alt="Metal" />
  <img src="https://img.shields.io/badge/PAPER-f5be3c?style=for-the-badge" alt="Paper" />
  <img src="https://img.shields.io/badge/ORGANIC-4bb446?style=for-the-badge" alt="Organic" />
  <img src="https://img.shields.io/badge/OTHER-dc6478?style=for-the-badge" alt="Other" />
</div>

---

## 🚀 Pipeline Capabilities

| Task | Engine / Backbone | Command | Output |
| :--- | :--- | :--- | :--- |
| **Detect** | `yolov8n.pt` | `optisort predict --source img.jpg --save` | Bounding boxes + material sorting + inference ms |
| **Track** | `yolov8n.pt` + `bytetrack.yaml` | `optisort track --source 0` | Persistent `#ID` tags + unique tracked item count |
| **Classify (YOLO)** | `yolov8n-cls.pt` | `optisort classify --source img.jpg` | Top-5 probabilities + latency |
| **Classify (PyTorch)** | `resnet34` / `mobilenet_v3` / `efficientnet_b0` | `python predict_classifier.py ...` | Custom-trained waste class probabilities |
| **Two-Stage Crops** | `YOLOv8` + `.pth` classifier | `optisort predict --classifier-weights best.pth` | Per-crop PyTorch classification inside YOLO boxes |
| **Validate** | `yolov8n.pt` | `optisort val --data dataset/data.yaml` | `mAP50` and `mAP50-95` metrics |
| **Export** | `onnx` / `torchscript` / `openvino` | `optisort export --format onnx` | Production deployment weights |

---

## 🧠 Supported Model Zoo & Export Formats

| Model | Task | Input Size | Role in OptiSort |
| :--- | :--- | :--- | :--- |
| `yolov8n.pt` | Object Detection & Tracking | `640×640` | Fast real-time localization + ByteTrack IDs |
| `yolov8n-cls.pt` | Image Classification | `224×224` | Ultralytics native top-k classification |
| `resnet34` | Two-Stage / Standalone Classifier | `224×224` | High-accuracy custom waste classification |
| `mobilenet_v3` | Two-Stage / Edge Classifier | `224×224` | Lightweight CPU/edge crop classification |
| `efficientnet_b0` | Two-Stage / Standalone Classifier | `224×224` | Balanced accuracy-to-parameter backbone |

**Export Runtimes:** `PyTorch (.pt / .pth)` · `ONNX (.onnx)` · `TorchScript (.torchscript)` · `OpenVINO` · `TensorRT (.engine)`

---

## 📦 Quickstart

### 1. Install Release Wheel (`v0.3.0`)
```powershell
pip install https://github.com/Nitro-Builds-Yash/optisort/releases/download/v0.3.0/optisort-0.3.0-py3-none-any.whl
```

### 2. Local Development Setup
```powershell
git clone https://github.com/Nitro-Builds-Yash/optisort.git
cd optisort
.\scripts\run_studio.ps1   # Windows PowerShell (or bash scripts/setup.sh on Linux/macOS)
```

### 3. Docker Deployment
```bash
docker build -t optisort-studio .
docker run -p 8501:8501 optisort-studio
```

---

## 🛠️ CLI & Python SDK

```powershell
# Detect on an image & save annotated output
optisort predict --source path/to/image.jpg --save

# Live webcam with ByteTrack tracking
optisort track --source 0

# Classify with YOLOv8-cls
optisort classify --model yolov8n-cls.pt --source path/to/image.jpg

# Train custom PyTorch classifier (folder-per-class dataset)
python train_classifier.py --data-path path/to/data --backbone resnet34 --epochs 15

# Validate & export to ONNX
optisort val --model yolov8n.pt --data dataset/data.yaml
optisort export --model yolov8n.pt --format onnx
```

```python
import cv2
from optisort import OptiSortDetector, OptiSortYoloClassifier

detector = OptiSortDetector("yolov8n.pt", confidence=0.35)
result = detector.predict(cv2.imread("bottle.jpg"), track=False)
print(result.category_counts, f"{result.inference_ms:.1f} ms")
```

---

<details>
<summary><strong>📁 Repository Architecture (Click to expand)</strong></summary>

```text
optisort/
├── .github/workflows/ci.yml      # GitHub Actions CI (compile, unittest, build)
├── assets/screenshots/           # OptiSort Studio UI screenshots
├── optisort/
│   ├── cfg/default.yaml          # Ultralytics-style default task/mode config
│   ├── cli.py                    # Unified `optisort` CLI
│   ├── categories.py             # Material category mapping & BGR colors
│   ├── detector.py               # YOLOv8 detection, ByteTrack tracking & Annotator
│   ├── runner.py                 # Image & webcam runners + two-stage builder
│   ├── yolo_classifier.py        # Ultralytics YOLOv8-cls wrapper
│   └── classification/           # PyTorch transfer-learning pipeline
├── scripts/                      # Cross-platform setup & launch scripts
├── tests/                        # Unit tests (`python -m unittest discover -s tests`)
├── app.py                        # OptiSort Studio (Streamlit + Altair Web UI)
├── Dockerfile                    # Containerized Streamlit Studio deployment
└── pyproject.toml                # Package metadata & `optisort` CLI entrypoint
```

</details>
