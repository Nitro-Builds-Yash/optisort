"""OptiSort Studio — Ultralytics-inspired, bold technical Streamlit frontend."""

import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw

from optisort.categories import CATEGORY_COLORS_BGR
from optisort.classification.engine import load_class_indices, predict_pil_image
from optisort.classification.model import SUPPORTED_BACKBONES, build_classifier
from optisort.detector import Detection, OptiSortDetector
from optisort.runner import build_detector_from_options
from optisort.yolo_classifier import OptiSortYoloClassifier

st.set_page_config(
    page_title="OptiSort Studio",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def bgr_to_hex(bgr: Tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


CATEGORY_HEX: Dict[str, str] = {cat: bgr_to_hex(bgr) for cat, bgr in CATEGORY_COLORS_BGR.items()}

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f17;
        color: #e5e7eb;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    .hero-banner {
        padding: 1.5rem 1.75rem;
        border-radius: 12px;
        background: linear-gradient(120deg, #090d16 0%, #111c2d 55%, #0b2d42 100%);
        border: 1px solid #1e3a5f;
        border-left: 6px solid #00d4ff;
        margin-bottom: 1.25rem;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
    }
    .hero-banner p {
        margin: 0.45rem 0 0 0;
        color: #94a3b8;
        font-size: 0.98rem;
    }
    .tech-badge {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        background: #0f172a;
        border: 1px solid #00d4ff;
        color: #00d4ff;
        margin-right: 0.4rem;
        margin-bottom: 0.55rem;
    }
    .task-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.85rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .task-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 1rem 1.1rem;
    }
    .task-tag {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 0.16rem 0.5rem;
        border-radius: 4px;
        margin-bottom: 0.45rem;
    }
    .task-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.15rem 0;
    }
    .task-desc {
        font-size: 0.84rem;
        color: #94a3b8;
        margin: 0;
    }
    .workflow-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .wf-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-top: 3px solid #00d4ff;
        border-radius: 8px;
        padding: 1rem;
    }
    .wf-step {
        font-size: 0.72rem;
        font-weight: 800;
        color: #00d4ff;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .wf-title {
        font-size: 1rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.25rem 0;
    }
    .wf-desc {
        font-size: 0.83rem;
        color: #94a3b8;
        margin: 0;
    }
    .cat-pill {
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #ffffff;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    div[data-testid="stMetric"] {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 0.8rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_detector(
    model_path: str,
    confidence: float,
    use_mapping: bool,
    classifier_weights: str,
    classifier_backbone: str,
    indices_path: str,
) -> OptiSortDetector:
    weights = classifier_weights.strip() or None
    if weights and not Path(weights).is_file():
        weights = None
    return build_detector_from_options(
        model_path=model_path,
        confidence=confidence,
        use_category_mapping=use_mapping,
        classifier_weights=weights,
        classifier_backbone=classifier_backbone,
        indices_path=indices_path,
    )


@st.cache_resource
def load_yolo_classifier(model_path: str) -> OptiSortYoloClassifier:
    return OptiSortYoloClassifier(model_path=model_path)


@st.cache_resource
def load_pytorch_classifier(
    backbone: str,
    num_classes: int,
    weights_path: str,
) -> tuple[torch.nn.Module, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pretrained = not bool(weights_path and Path(weights_path).is_file())
    model = build_classifier(
        backbone=backbone,
        num_classes=num_classes,
        pretrained=use_pretrained,
    ).to(device)
    if weights_path and Path(weights_path).is_file():
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    return model, device


def pil_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_demo_sample_image() -> Image.Image:
    """Generate a synthetic visual test card for instant preview."""
    img = Image.new("RGB", (640, 360), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, 616, 336], outline=(0, 212, 255), width=2)
    draw.text((42, 40), "OPTISORT VISUAL ENCODING & COLOR PALETTE", fill=(0, 212, 255))
    blocks = [
        ("PLASTIC", (235, 140, 40), (48, 86, 168, 276)),
        ("GLASS", (50, 200, 180), (188, 86, 308, 276)),
        ("METAL", (160, 160, 160), (328, 86, 448, 276)),
        ("ORGANIC", (75, 180, 70), (468, 86, 588, 276)),
    ]
    for label, color, box in blocks:
        draw.rectangle(box, fill=color, outline=(248, 250, 252), width=2)
        draw.text((box[0] + 10, box[3] + 12), label, fill=(229, 231, 235))
    return img


def build_category_chart(df: pd.DataFrame) -> alt.Chart:
    counts = df["Category"].value_counts().rename_axis("Category").reset_index(name="Count")
    domain = list(CATEGORY_HEX.keys())
    range_colors = [CATEGORY_HEX[k] for k in domain]

    bars = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4, height=24)
        .encode(
            x=alt.X("Count:Q", title="Detected Count", axis=alt.Axis(gridColor="#1f2937", labelColor="#94a3b8", titleColor="#cbd5e1")),
            y=alt.Y("Category:N", sort="-x", title=None, axis=alt.Axis(labelColor="#f8fafc", labelFontWeight="bold")),
            color=alt.Color("Category:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=["Category", "Count"],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=6, color="#f8fafc", fontWeight="bold").encode(
        text="Count:Q"
    )
    return (bars + labels).properties(height=210, background="#111827").configure_view(strokeWidth=0)


def build_confidence_chart(df: pd.DataFrame, threshold_pct: float) -> alt.Chart:
    df_plot = df.reset_index().rename(columns={"index": "Item"})
    df_plot["ItemLabel"] = df_plot.apply(lambda r: f"#{r['Item'] + 1} {r['Raw Label']}", axis=1)
    domain = list(CATEGORY_HEX.keys())
    range_colors = [CATEGORY_HEX[k] for k in domain]

    bars = (
        alt.Chart(df_plot)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("ItemLabel:N", sort=None, title="Detected Object", axis=alt.Axis(labelColor="#cbd5e1", labelAngle=-25)),
            y=alt.Y("Confidence:Q", scale=alt.Scale(domain=[0, 100]), title="Confidence (%)", axis=alt.Axis(gridColor="#1f2937", labelColor="#94a3b8")),
            color=alt.Color("Category:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=["ItemLabel", "Category", "Confidence"],
        )
    )
    rule = alt.Chart(pd.DataFrame({"y": [threshold_pct]})).mark_rule(
        color="#00d4ff", strokeDash=[5, 4], strokeWidth=2
    ).encode(y="y:Q")

    return (bars + rule).properties(height=210, background="#111827").configure_view(strokeWidth=0)


def build_model_zoo_chart() -> alt.Chart:
    zoo = pd.DataFrame(
        [
            {"Model": "YOLOv8n", "Params (M)": 3.2, "Task": "Detection & Tracking", "Color": "#00d4ff"},
            {"Model": "YOLOv8n-cls", "Params (M)": 2.7, "Task": "YOLO Classification", "Color": "#6366f1"},
            {"Model": "MobileNetV3", "Params (M)": 2.5, "Task": "Edge Crop Classifier", "Color": "#10b981"},
            {"Model": "EfficientNetB0", "Params (M)": 5.3, "Task": "Balanced Classifier", "Color": "#f59e0b"},
            {"Model": "ResNet34", "Params (M)": 21.8, "Task": "High-Capacity Classifier", "Color": "#ef4444"},
        ]
    )
    bars = (
        alt.Chart(zoo)
        .mark_bar(cornerRadiusEnd=4, height=22)
        .encode(
            x=alt.X("Params (M):Q", axis=alt.Axis(gridColor="#1f2937", labelColor="#94a3b8", titleColor="#cbd5e1")),
            y=alt.Y("Model:N", sort="x", title=None, axis=alt.Axis(labelColor="#f8fafc", labelFontWeight="bold")),
            color=alt.Color("Model:N", scale=alt.Scale(domain=zoo["Model"].tolist(), range=zoo["Color"].tolist()), legend=None),
            tooltip=["Model", "Params (M)", "Task"],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=6, color="#f8fafc", fontWeight="bold").encode(
        text="Params (M):Q"
    )
    return (bars + labels).properties(height=220, background="#111827").configure_view(strokeWidth=0)


def extract_crops(pil_image: Image.Image, detections: List[Detection]) -> List[Tuple[str, float, Image.Image]]:
    crops = []
    w, h = pil_image.size
    for det in detections[:8]:
        x1, y1, x2, y2 = det.box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            crops.append((det.category, det.confidence, pil_image.crop((x1, y1, x2, y2))))
    return crops


def render_category_legend() -> None:
    pills = [
        f'<span class="cat-pill" style="background:{hex_c};">{cat}</span>'
        for cat, hex_c in CATEGORY_HEX.items()
    ]
    st.markdown("".join(pills), unsafe_allow_html=True)


# --- Header ---
st.markdown(
    """
    <div class="hero-banner">
        <div>
            <span class="tech-badge">YOLOv8</span>
            <span class="tech-badge">ByteTrack</span>
            <span class="tech-badge">PyTorch</span>
            <span class="tech-badge">ONNX / TorchScript</span>
            <span class="tech-badge">Docker</span>
        </div>
        <h1>♻️ OptiSort Studio</h1>
        <p>Ultralytics-inspired computer vision workspace for real-time object detection, ByteTrack tracking, two-stage material classification, and batch analytics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Engine Configuration")
    mode = st.radio(
        "Active Pipeline",
        [
            "Object Detection (YOLOv8)",
            "Image Classification (YOLOv8-cls)",
            "Image Classification (PyTorch)",
        ],
    )

    confidence = 0.35
    if mode == "Object Detection (YOLOv8)":
        model_path = st.text_input("YOLO Detection Weights", value="yolov8n.pt")
        confidence = st.slider("Confidence Threshold", 0.10, 0.95, 0.35, 0.05)
        use_mapping = st.checkbox("Map COCO labels to recycling categories", value=True)
        use_two_stage = st.checkbox("Two-Stage Crop Classifier (.pth)", value=False)
        if use_two_stage:
            crop_weights = st.text_input("Crop Classifier Weights (.pth)", value="")
            crop_backbone = st.selectbox("Crop Classifier Backbone", SUPPORTED_BACKBONES, index=0)
            crop_indices = st.text_input("Crop Class Indices JSON", value="class_indices.json")
        else:
            crop_weights, crop_backbone, crop_indices = "", "resnet34", "class_indices.json"
    elif mode == "Image Classification (YOLOv8-cls)":
        cls_model_path = st.text_input("YOLO Classification Weights", value="yolov8n-cls.pt")
    else:
        backbone = st.selectbox("Backbone", SUPPORTED_BACKBONES, index=0)
        indices_path = st.text_input("Class Indices JSON", value="class_indices.json")
        weights_path = st.text_input("Trained Weights (.pth, optional)", value="")

    st.divider()
    st.caption("Material Color Palette")
    render_category_legend()

# --- Tabs ---
tab_index, tab_single, tab_batch = st.tabs(
    ["🏠 Overview & Model Zoo", "🎯 Live Detection & Crops", "📦 Batch Analytics"]
)

with tab_index:
    st.subheader("Supported Vision Tasks")
    st.markdown(
        """
        <div class="task-grid">
            <div class="task-card" style="border-top: 3px solid #00d4ff;">
                <span class="task-tag" style="background:#0c4a6e; color:#38bdf8;">Detect</span>
                <div class="task-title">YOLOv8n Object Detection</div>
                <p class="task-desc">Localizes recyclable items with bounding boxes, confidence scores, and material color coding.</p>
            </div>
            <div class="task-card" style="border-top: 3px solid #10b981;">
                <span class="task-tag" style="background:#064e3b; color:#34d399;">Track</span>
                <div class="task-title">ByteTrack Multi-Object ID</div>
                <p class="task-desc">Maintains persistent #ID tags across webcam/video frames for accurate unique-item counting.</p>
            </div>
            <div class="task-card" style="border-top: 3px solid #f59e0b;">
                <span class="task-tag" style="background:#451a03; color:#fbbf24;">Classify</span>
                <div class="task-title">YOLOv8-cls &amp; PyTorch</div>
                <p class="task-desc">Supports native YOLOv8-cls plus ResNet34, MobileNetV3, and EfficientNetB0 transfer learning.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("4-Stage Processing Pipeline")
    st.markdown(
        """
        <div class="workflow-grid">
            <div class="wf-card">
                <div class="wf-step">01 / Ingest</div>
                <div class="wf-title">Image / Stream</div>
                <p class="wf-desc">Uploaded images, camera snapshots, batch folders, or live webcam.</p>
            </div>
            <div class="wf-card">
                <div class="wf-step">02 / Localize</div>
                <div class="wf-title">YOLOv8 + ByteTrack</div>
                <p class="wf-desc">Detects bounding boxes and assigns persistent tracking IDs.</p>
            </div>
            <div class="wf-card">
                <div class="wf-step">03 / Classify</div>
                <div class="wf-title">Two-Stage Crop AI</div>
                <p class="wf-desc">Maps COCO labels or runs PyTorch crop classification.</p>
            </div>
            <div class="wf-card">
                <div class="wf-step">04 / Export</div>
                <div class="wf-title">Telemetry &amp; ONNX</div>
                <p class="wf-desc">Altair charts, PNG/JSON/CSV reports, and ONNX export.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_zoo, col_preview = st.columns([1.15, 1])
    with col_zoo:
        st.subheader("Model Zoo Footprint (Parameters)")
        st.altair_chart(build_model_zoo_chart(), use_container_width=True)
        with st.expander("📋 View Full Model Zoo & Export Matrix"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Model": "yolov8n.pt", "Task": "Detect / Track", "Input": "640×640", "Export": "ONNX, TorchScript, OpenVINO"},
                        {"Model": "yolov8n-cls.pt", "Task": "Classify (YOLO)", "Input": "224×224", "Export": "ONNX, TorchScript, OpenVINO"},
                        {"Model": "resnet34", "Task": "Classify (PyTorch)", "Input": "224×224", "Export": "PyTorch (.pth)"},
                        {"Model": "mobilenet_v3", "Task": "Edge Crop Classifier", "Input": "224×224", "Export": "PyTorch (.pth)"},
                        {"Model": "efficientnet_b0", "Task": "Balanced Classifier", "Input": "224×224", "Export": "PyTorch (.pth)"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    with col_preview:
        st.subheader("Visual Encoding & Quickstart")
        st.image(make_demo_sample_image(), caption="Material Category Color Encoding", use_container_width=True)
        q_cli, q_py, q_doc = st.tabs(["CLI", "Python SDK", "Docker"])
        with q_cli:
            st.code(
                "optisort predict --source image.jpg --save\n"
                "optisort track --source 0\n"
                "optisort export --model yolov8n.pt --format onnx",
                language="powershell",
            )
        with q_py:
            st.code(
                "from optisort import OptiSortDetector\n"
                "detector = OptiSortDetector('yolov8n.pt', confidence=0.35)\n"
                "res = detector.predict(frame)\n"
                "print(res.category_counts)",
                language="python",
            )
        with q_doc:
            st.code(
                "docker build -t optisort-studio .\n"
                "docker run -p 8501:8501 optisort-studio",
                language="bash",
            )

with tab_single:
    c_src, c_sample = st.columns([2, 1])
    with c_src:
        input_mode = st.radio("Input Source", ["Upload Image", "Camera Snapshot"], horizontal=True)
    with c_sample:
        use_sample = st.toggle("Use Built-in Test Card", value=False)

    uploaded = None
    if not use_sample:
        uploaded = (
            st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], key="single_upload")
            if input_mode == "Upload Image"
            else st.camera_input("Take a snapshot")
        )

    pil_image = make_demo_sample_image() if use_sample else (Image.open(uploaded).convert("RGB") if uploaded else None)

    if pil_image is not None:
        if mode == "Object Detection (YOLOv8)":
            with st.status("Running YOLOv8 inference...", expanded=False) as status:
                image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                detector = load_detector(
                    model_path,
                    confidence,
                    use_mapping,
                    crop_weights,
                    crop_backbone,
                    crop_indices,
                )
                result = detector.predict(image_bgr)
                status.update(label=f"Completed in {result.inference_ms:.1f} ms", state="complete")

            annotated_pil = Image.fromarray(cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB))
            available_cats = sorted({d.category for d in result.detections})
            selected_cats = st.multiselect("Filter Categories", options=available_cats, default=available_cats)
            filtered_dets = [d for d in result.detections if d.category in selected_cats]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Items Detected", len(filtered_dets))
            k2.metric("Categories", len({d.category for d in filtered_dets}))
            avg_conf = (sum(d.confidence for d in filtered_dets) / len(filtered_dets) * 100) if filtered_dets else 0.0
            k3.metric("Mean Confidence", f"{avg_conf:.1f}%")
            k4.metric("Latency", f"{result.inference_ms:.1f} ms")

            col_img, col_charts = st.columns([1.35, 1])
            with col_img:
                show_compare = st.checkbox("Side-by-Side Original Comparison", value=False)
                if show_compare:
                    c1, c2 = st.columns(2)
                    c1.image(pil_image, caption="Original", use_container_width=True)
                    c2.image(annotated_pil, caption="Annotated", use_container_width=True)
                else:
                    st.image(annotated_pil, caption="OptiSort Detection Output", use_container_width=True)

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "⬇️ Download Annotated PNG",
                    data=pil_to_png_bytes(annotated_pil),
                    file_name="optisort_annotated.png",
                    mime="image/png",
                    use_container_width=True,
                )
                report_payload = [
                    {
                        "category": d.category,
                        "raw_label": d.raw_label,
                        "confidence": round(d.confidence, 4),
                        "box": list(d.box),
                    }
                    for d in filtered_dets
                ]
                dl2.download_button(
                    "⬇️ Download JSON Telemetry",
                    data=json.dumps(report_payload, indent=2),
                    file_name="optisort_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

            with col_charts:
                if not filtered_dets:
                    st.info("No detections above the current threshold. Upload a real photo with bottles, cups, fruit, or books.")
                else:
                    df_dets = pd.DataFrame(
                        [
                            {
                                "Category": d.category,
                                "Raw Label": d.raw_label,
                                "Confidence": round(d.confidence * 100, 1),
                            }
                            for d in filtered_dets
                        ]
                    )
                    st.markdown("**Category Distribution**")
                    st.altair_chart(build_category_chart(df_dets), use_container_width=True)
                    st.markdown("**Per-Object Confidence vs. Threshold**")
                    st.altair_chart(build_confidence_chart(df_dets, confidence * 100), use_container_width=True)

            crops = extract_crops(pil_image, filtered_dets)
            if crops:
                st.subheader("Detected Object Crops")
                crop_cols = st.columns(min(4, len(crops)))
                for idx, (cat, conf, crop_img) in enumerate(crops):
                    crop_cols[idx % len(crop_cols)].image(
                        crop_img,
                        caption=f"{cat} ({conf:.0%})",
                        use_container_width=True,
                    )

        elif mode == "Image Classification (YOLOv8-cls)":
            yolo_cls = load_yolo_classifier(cls_model_path)
            pred = yolo_cls.predict(pil_image, top_k=5)

            col1, col2 = st.columns([1.3, 1])
            with col1:
                st.image(pil_image, caption="Input Image", use_container_width=True)
            with col2:
                st.metric("Top Prediction", pred.top_label, delta=f"{pred.top_confidence:.1%}")
                if pred.inference_ms > 0:
                    st.caption(f"Latency: {pred.inference_ms:.1f} ms")
                df_cls = pd.DataFrame(
                    [{"Label": lbl, "Probability (%)": round(p * 100, 1)} for lbl, p in pred.ranked]
                )
                chart = (
                    alt.Chart(df_cls)
                    .mark_bar(cornerRadiusEnd=4, color="#00d4ff")
                    .encode(
                        x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Label:N", sort="-x", title=None),
                        tooltip=["Label", "Probability (%)"],
                    )
                    .properties(height=220, background="#111827")
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(chart, use_container_width=True)

        else:
            class_indices = load_class_indices(indices_path)
            model, device = load_pytorch_classifier(backbone, len(class_indices), weights_path)
            ranked = predict_pil_image(model, pil_image, class_indices, device)

            col1, col2 = st.columns([1.3, 1])
            with col1:
                st.image(pil_image, caption="Input Image", use_container_width=True)
            with col2:
                top_label, top_prob = ranked[0]
                st.metric("Top Prediction", top_label, delta=f"{top_prob:.1%}")
                for label, prob in ranked:
                    st.progress(prob, text=f"{label}: {prob:.1%}")
                if not (weights_path and Path(weights_path).is_file()):
                    st.caption("No `.pth` weights loaded; using untrained head on ImageNet backbone.")

with tab_batch:
    st.subheader("Batch Image Processing & Telemetry")
    batch_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if batch_files:
        if mode != "Object Detection (YOLOv8)":
            st.warning("Switch **Active Pipeline** in the sidebar to `Object Detection (YOLOv8)` for batch mode.")
        else:
            detector = load_detector(
                model_path,
                confidence,
                use_mapping,
                crop_weights,
                crop_backbone,
                crop_indices,
            )
            progress = st.progress(0, text="Processing batch...")
            rows: List[dict] = []
            gallery: List[tuple[str, Image.Image]] = []

            for idx, file in enumerate(batch_files):
                pil_img = Image.open(file).convert("RGB")
                bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                res = detector.predict(bgr)
                ann_pil = Image.fromarray(cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB))
                gallery.append((file.name, ann_pil))

                for d in res.detections:
                    rows.append(
                        {
                            "Image": file.name,
                            "Category": d.category,
                            "Raw Label": d.raw_label,
                            "Confidence": round(d.confidence * 100, 1),
                        }
                    )
                progress.progress((idx + 1) / len(batch_files), text=f"Processed {idx + 1}/{len(batch_files)} images")

            if rows:
                df_batch = pd.DataFrame(rows)
                b1, b2, b3 = st.columns(3)
                b1.metric("Images Processed", len(batch_files))
                b2.metric("Total Detections", len(df_batch))
                b3.metric("Dominant Category", df_batch["Category"].mode().iloc[0])

                st.altair_chart(build_category_chart(df_batch), use_container_width=True)
                st.dataframe(df_batch, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Download Batch CSV Report",
                    data=df_batch.to_csv(index=False).encode("utf-8"),
                    file_name="optisort_batch_report.csv",
                    mime="text/csv",
                )
            else:
                st.info("No objects detected across the uploaded batch.")

            st.subheader("Annotated Batch Gallery")
            cols = st.columns(min(3, len(gallery)))
            for idx, (fname, img) in enumerate(gallery):
                cols[idx % len(cols)].image(img, caption=fname, use_container_width=True)
