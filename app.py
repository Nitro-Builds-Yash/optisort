"""OptiSort Studio — Hybrid Professional + Gamified Computer Vision Workspace."""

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

# --- Session State for Gamified Telemetry ---
if "total_sorted" not in st.session_state:
    st.session_state.total_sorted = 0
if "scans_completed" not in st.session_state:
    st.session_state.scans_completed = 0
if "best_latency_ms" not in st.session_state:
    st.session_state.best_latency_ms = None


def get_operator_rank(xp: int) -> Tuple[str, float, int]:
    if xp < 100:
        return "🌱 Level 1 · Rookie Sorter", xp / 100.0, 100
    if xp < 250:
        return "⚡ Level 2 · Eco Specialist", (xp - 100) / 150.0, 250
    return "🏆 Level 3 · Vision Master", 1.0, 250


def bgr_to_hex(bgr: Tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


CATEGORY_HEX: Dict[str, str] = {cat: bgr_to_hex(bgr) for cat, bgr in CATEGORY_COLORS_BGR.items()}
CATEGORY_ICONS: Dict[str, str] = {
    "Plastic": "🧴",
    "Glass": "🍾",
    "Metal": "🥫",
    "Paper": "📄",
    "Organic": "🍎",
    "Other": "📦",
}

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    .hero-banner {
        padding: 1.5rem 1.75rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #0f172a 0%, #1a103d 52%, #064e3b 100%);
        border: 1px solid #30363d;
        border-left: 6px solid #10b981;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
    }
    .hero-banner p {
        margin: 0.45rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.98rem;
    }
    .tech-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        background: rgba(139, 92, 246, 0.16);
        border: 1px solid #8b5cf6;
        color: #ddd6fe;
        margin-right: 0.4rem;
        margin-bottom: 0.55rem;
    }
    .guide-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.9rem;
        margin: 0.6rem 0 1.25rem 0;
    }
    .guide-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1rem 1.15rem;
    }
    .guide-num {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 800;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
    }
    .guide-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.15rem 0;
    }
    .guide-desc {
        font-size: 0.85rem;
        color: #9ca3af;
        margin: 0;
    }
    .xp-box {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 0.8rem 0.9rem;
        margin-bottom: 0.75rem;
    }
    .achieve-pill {
        display: inline-block;
        padding: 0.22rem 0.55rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid #10b981;
        color: #6ee7b7;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    .cat-pill {
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #ffffff;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    div[data-testid="stMetric"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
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
    """Generate a vibrant visual reference card for instant preview."""
    img = Image.new("RGB", (640, 360), color=(13, 17, 23))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 620, 340], outline=(16, 185, 129), width=3)
    draw.text((40, 38), "OPTISORT VISUAL GUIDE - MATERIAL COLOR ZONES", fill=(16, 185, 129))
    blocks = [
        ("PLASTIC", (235, 140, 40), (44, 84, 164, 274)),
        ("GLASS", (50, 200, 180), (184, 84, 304, 274)),
        ("METAL", (160, 160, 160), (324, 84, 444, 274)),
        ("ORGANIC", (75, 180, 70), (464, 84, 584, 274)),
    ]
    for label, color, box in blocks:
        draw.rectangle(box, fill=color, outline=(248, 250, 252), width=2)
        draw.text((box[0] + 10, box[3] + 12), label, fill=(230, 237, 243))
    return img


def build_category_chart(df: pd.DataFrame) -> alt.Chart:
    counts = df["Category"].value_counts().rename_axis("Category").reset_index(name="Count")
    domain = list(CATEGORY_HEX.keys())
    range_colors = [CATEGORY_HEX[k] for k in domain]

    bars = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=5, height=24)
        .encode(
            x=alt.X("Count:Q", title="Items", axis=alt.Axis(gridColor="#30363d", labelColor="#9ca3af", titleColor="#cbd5e1")),
            y=alt.Y("Category:N", sort="-x", title=None, axis=alt.Axis(labelColor="#f8fafc", labelFontWeight="bold")),
            color=alt.Color("Category:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=["Category", "Count"],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=6, color="#f8fafc", fontWeight="bold").encode(
        text="Count:Q"
    )
    return (bars + labels).properties(height=210, background="#161b22").configure_view(strokeWidth=0)


def build_confidence_chart(df: pd.DataFrame, threshold_pct: float) -> alt.Chart:
    df_plot = df.reset_index().rename(columns={"index": "Item"})
    df_plot["ItemLabel"] = df_plot.apply(lambda r: f"#{r['Item'] + 1} {r['Raw Label']}", axis=1)
    domain = list(CATEGORY_HEX.keys())
    range_colors = [CATEGORY_HEX[k] for k in domain]

    bars = (
        alt.Chart(df_plot)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("ItemLabel:N", sort=None, title="Detected Object", axis=alt.Axis(labelColor="#cbd5e1", labelAngle=-25)),
            y=alt.Y("Confidence:Q", scale=alt.Scale(domain=[0, 100]), title="Confidence (%)", axis=alt.Axis(gridColor="#30363d", labelColor="#9ca3af")),
            color=alt.Color("Category:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=["ItemLabel", "Category", "Confidence"],
        )
    )
    rule = alt.Chart(pd.DataFrame({"y": [threshold_pct]})).mark_rule(
        color="#10b981", strokeDash=[5, 4], strokeWidth=2
    ).encode(y="y:Q")

    return (bars + rule).properties(height=210, background="#161b22").configure_view(strokeWidth=0)


def build_model_zoo_chart() -> alt.Chart:
    zoo = pd.DataFrame(
        [
            {"Model": "YOLOv8n", "Params (M)": 3.2, "Task": "Detection & Tracking", "Color": "#10b981"},
            {"Model": "YOLOv8n-cls", "Params (M)": 2.7, "Task": "YOLO Classification", "Color": "#8b5cf6"},
            {"Model": "MobileNetV3", "Params (M)": 2.5, "Task": "Edge Crop Classifier", "Color": "#06b6d4"},
            {"Model": "EfficientNetB0", "Params (M)": 5.3, "Task": "Balanced Classifier", "Color": "#f59e0b"},
            {"Model": "ResNet34", "Params (M)": 21.8, "Task": "High-Capacity Classifier", "Color": "#ec4899"},
        ]
    )
    bars = (
        alt.Chart(zoo)
        .mark_bar(cornerRadiusEnd=5, height=22)
        .encode(
            x=alt.X("Params (M):Q", axis=alt.Axis(gridColor="#30363d", labelColor="#9ca3af", titleColor="#cbd5e1")),
            y=alt.Y("Model:N", sort="x", title=None, axis=alt.Axis(labelColor="#f8fafc", labelFontWeight="bold")),
            color=alt.Color("Model:N", scale=alt.Scale(domain=zoo["Model"].tolist(), range=zoo["Color"].tolist()), legend=None),
            tooltip=["Model", "Params (M)", "Task"],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=6, color="#f8fafc", fontWeight="bold").encode(
        text="Params (M):Q"
    )
    return (bars + labels).properties(height=220, background="#161b22").configure_view(strokeWidth=0)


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
        f'<span class="cat-pill" style="background:{hex_c};">{CATEGORY_ICONS.get(cat, "")} {cat}</span>'
        for cat, hex_c in CATEGORY_HEX.items()
    ]
    st.markdown("".join(pills), unsafe_allow_html=True)


def record_scan(item_count: int, latency_ms: float) -> None:
    st.session_state.scans_completed += 1
    st.session_state.total_sorted += item_count
    if latency_ms > 0:
        if st.session_state.best_latency_ms is None or latency_ms < st.session_state.best_latency_ms:
            st.session_state.best_latency_ms = latency_ms


# --- Header ---
st.markdown(
    """
    <div class="hero-banner">
        <div>
            <span class="tech-badge">YOLOv8</span>
            <span class="tech-badge">ByteTrack</span>
            <span class="tech-badge">PyTorch</span>
            <span class="tech-badge">ONNX Export</span>
            <span class="tech-badge">Live Telemetry</span>
        </div>
        <h1>♻️ OptiSort Studio</h1>
        <p>Hybrid computer vision workspace — easy 3-step material sorting, real-time object detection, and interactive analytics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar (Gamified Operator HUD + Settings) ---
with st.sidebar:
    xp = st.session_state.total_sorted * 10 + st.session_state.scans_completed * 5
    rank_label, rank_prog, next_xp = get_operator_rank(xp)

    st.markdown('<div class="xp-box">', unsafe_allow_html=True)
    st.markdown(f"**{rank_label}**")
    st.progress(min(rank_prog, 1.0), text=f"{xp} / {next_xp} XP · {st.session_state.total_sorted} items sorted")
    badges = []
    if st.session_state.scans_completed >= 1:
        badges.append("🎯 First Scan")
    if st.session_state.total_sorted >= 5:
        badges.append("♻️ Eco Sorter")
    if st.session_state.best_latency_ms is not None and st.session_state.best_latency_ms < 500:
        badges.append("⚡ Fast Inference")
    if badges:
        st.markdown("".join(f'<span class="achieve-pill">{b}</span>' for b in badges), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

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
    st.caption("Material Color Key")
    render_category_legend()

# --- Tabs ---
tab_index, tab_single, tab_batch = st.tabs(
    ["🏠 How It Works & Model Zoo", "🎯 Live Detection & Crops", "📦 Batch Analytics"]
)

with tab_index:
    st.subheader("Easy 3-Step Sorting Workflow")
    st.markdown(
        """
        <div class="guide-grid">
            <div class="guide-card" style="border-top: 4px solid #10b981;">
                <span class="guide-num" style="background:#064e3b; color:#6ee7b7;">STEP 1 · INPUT</span>
                <div class="guide-title">Drop Photo or Snapshot</div>
                <p class="guide-desc">Open <b>Live Detection</b>, upload any image or use your webcam—no setup required.</p>
            </div>
            <div class="guide-card" style="border-top: 4px solid #8b5cf6;">
                <span class="guide-num" style="background:#2e1065; color:#ddd6fe;">STEP 2 · DETECT & SORT</span>
                <div class="guide-title">AI Boxes &amp; Material Tags</div>
                <p class="guide-desc">YOLOv8 locates each item and classifies it into Plastic, Glass, Metal, Paper, or Organic.</p>
            </div>
            <div class="guide-card" style="border-top: 4px solid #f59e0b;">
                <span class="guide-num" style="background:#451a03; color:#fde68a;">STEP 3 · SCORE & EXPORT</span>
                <div class="guide-title">Earn XP &amp; Download</div>
                <p class="guide-desc">Inspect cropped objects, view confidence charts, earn Sorting XP, and export PNG/JSON/CSV.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Detection Engine", "YOLOv8n", "Real-Time")
    m2.metric("Tracker", "ByteTrack", "Multi-Object #ID")
    m3.metric("PyTorch Backbones", "3", "ResNet · MobileNet · EfficientNet")
    m4.metric("Session XP", f"{xp} XP", f"{st.session_state.scans_completed} scans")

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
        st.subheader("Color Zones & Quickstart")
        st.image(make_demo_sample_image(), caption="Color-Coded Material Zones", use_container_width=True)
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
    st.markdown("**Step 1:** Choose an image or toggle the built-in test card.")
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
            with st.status("Step 2: Running YOLOv8 detection & sorting...", expanded=False) as status:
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
                record_scan(len(result.detections), result.inference_ms)
                status.update(
                    label=f"Done in {result.inference_ms:.1f} ms · +{len(result.detections) * 10 + 5} XP earned!",
                    state="complete",
                )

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
                    st.info("No detections above the current threshold. Upload a photo with bottles, cups, fruit, or books.")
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
                        caption=f"{CATEGORY_ICONS.get(cat, '')} {cat} ({conf:.0%})",
                        use_container_width=True,
                    )

        elif mode == "Image Classification (YOLOv8-cls)":
            yolo_cls = load_yolo_classifier(cls_model_path)
            pred = yolo_cls.predict(pil_image, top_k=5)
            record_scan(1, pred.inference_ms)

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
                    .mark_bar(cornerRadiusEnd=4, color="#8b5cf6")
                    .encode(
                        x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Label:N", sort="-x", title=None),
                        tooltip=["Label", "Probability (%)"],
                    )
                    .properties(height=220, background="#161b22")
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(chart, use_container_width=True)

        else:
            class_indices = load_class_indices(indices_path)
            model, device = load_pytorch_classifier(backbone, len(class_indices), weights_path)
            ranked = predict_pil_image(model, pil_image, class_indices, device)
            record_scan(1, 0.0)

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
                record_scan(len(res.detections), res.inference_ms)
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
