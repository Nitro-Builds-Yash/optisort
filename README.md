<div align="center">
  <h1>♻️ OPTISORT STUDIO</h1>
  <p>
    <strong>Real-Time Recyclable Material Detection, ByteTrack Multi-Object Tracking &amp; Two-Stage Classification</strong>
  </p>

  <p>
    <a href="https://github.com/Nitro-Builds-Yash/optisort/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/RELEASE-v0.3.0-00d4ff?style=for-the-badge&labelColor=0b0f17" alt="Release v0.3.0"></a>
    <a href="https://github.com/Nitro-Builds-Yash/optisort/actions"><img src="https://img.shields.io/badge/CI-PASSING-22c55e?style=for-the-badge&labelColor=0b0f17" alt="CI"></a>
    <img src="https://img.shields.io/badge/PYTHON-3.10%2B-3776ab?style=for-the-badge&labelColor=0b0f17&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/YOLO-v8-0052cc?style=for-the-badge&labelColor=0b0f17" alt="YOLOv8">
    <img src="https://img.shields.io/badge/PYTORCH-2.x-ee4c2c?style=for-the-badge&labelColor=0b0f17&logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/DOCKER-READY-2496ed?style=for-the-badge&labelColor=0b0f17&logo=docker&logoColor=white" alt="Docker">
  </p>

  <p>
    <a href="#-system-workflow">Workflow</a> •
    <a href="#-optisort-studio-ui">Studio UI</a> •
    <a href="#-pipeline-capabilities">Capabilities</a> •
    <a href="#-quickstart">Quickstart</a> •
    <a href="#-cli--python-sdk">CLI &amp; SDK</a>
  </p>
</div>

---

## ⚡ System Workflow

```mermaid
flowchart LR
    A["📷 Input Stream<br/>Image / Batch / Webcam"] --> B["🎯 YOLOv8n Detector<br/>Bounding Boxes + Latency"]
    B --> C{"🔍 Mode?"}
    C -- "Live Video" --> D["🛰️ ByteTrack<br/>Persistent #IDs"]
    C -- "Single / Batch" --> E["✂️ Crop Extractor<br/>ROI Thumbnails"]
    D --> F["♻️ Material Mapper<br/>Plastic · Glass · Metal · Paper · Organic"]
    E --> G["🧠 Two-Stage PyTorch<br/>ResNet34 / MobileNetV3 / EfficientNetB0"]
    F --> H["📊 OptiSort Studio &amp; Export<br/>Altair Charts · JSON/CSV · ONNX"]
    G --> H
```

---

## 🖥️ OptiSort Studio UI

Launch the dark-technical Streamlit workspace (`streamlit run app.py`):

| Tab | Purpose | Key Features |
| :--- | :--- | :--- |
| **🏠 Overview & Workflow** | System index & architecture | 4-stage pipeline cards, engine KPIs, color-encoding test card, CLI quickstart |
| **🎯 Live Detection & Crops** | Single image & camera inference | Side-by-side comparison, Altair category & confidence-threshold charts, **detected object crop thumbnails**, PNG & JSON export |
| **📦 Batch Analytics** | Multi-image sorting telemetry | Progress-tracked batch inference, aggregated Altair bar chart, interactive table, CSV export, annotated gallery |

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
