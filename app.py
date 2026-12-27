"""OptiSort Workbench — Glassmorphic, easy-to-understand computer vision UI."""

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
    page_title="OptiSort Workbench",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def bgr_to_hex(bgr: Tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


CATEGORY_HEX: Dict[str, str] = {cat: bgr_to_hex(bgr) for cat, bgr in CATEGORY_COLORS_BGR.items()}

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 12% 15%, rgba(56, 189, 248, 0.18) 0%, transparent 38%),
            radial-gradient(circle at 88% 12%, rgba(168, 85, 247, 0.18) 0%, transparent 40%),
            radial-gradient(circle at 50% 88%, rgba(255, 107, 74, 0.12) 0%, transparent 42%),
            #07090f;
        color: #f8fafc;
    }
    .glass-hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1.25rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.08) 0%, rgba(255, 255, 255, 0.03) 100%);
        border: 1px solid rgba(255, 255, 255, 0.16);
        box-shadow: 0 12px 36px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.18);
        backdrop-filter: blur(20px) saturate(160%);
        margin-bottom: 1rem;
    }
    .wb-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: #ffffff;
        margin: 0;
    }
    .wb-sub {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0.25rem 0 0 0;
    }
    .wb-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #38bdf8;
        margin-right: 0.55rem;
        box-shadow: 0 0 12px #38bdf8;
    }
    .wb-chips {
        display: flex;
        gap: 0.45rem;
        flex-wrap: wrap;
    }
    .wb-chip {
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.18);
        color: #e2e8f0;
        backdrop-filter: blur(10px);
    }
    .step-glass-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.9rem;
        margin: 0.5rem 0 1.15rem 0;
    }
    .step-glass {
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.065), rgba(255, 255, 255, 0.02));
        border: 1px solid rgba(255, 255, 255, 0.13);
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(16px) saturate(150%);
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
    }
    .step-badge {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
    .step-title {
        font-size: 1rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0.1rem 0;
    }
    .step-text {
        font-size: 0.83rem;
        color: #cbd5e1;
        margin: 0;
        line-height: 1.4;
    }
    .cat-tag {
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        color: #ffffff;
        margin-right: 0.32rem;
        margin-bottom: 0.32rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
    }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.045);
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.28);
        backdrop-filter: blur(14px);
        border-radius: 14px;
        padding: 0.8rem 1rem;
    }
    div[data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 12px;
        padding: 0.25rem 0.45rem;
        backdrop-filter: blur(12px);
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


def make_sample_scene() -> Image.Image:
    """Create a clean calibration & material color spectrum reference image."""
    img = Image.new("RGB", (720, 340), color=(11, 15, 25))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 704, 324], outline=(56, 189, 248), width=2)
    draw.text((34, 30), "OPTISORT CALIBRATION · MATERIAL COLOR SPECTRUM", fill=(186, 230, 253))
    zones = [
        ("PLASTIC", (235, 140, 40), (36, 70, 152, 260)),
        ("GLASS", (50, 200, 180), (170, 70, 286, 260)),
        ("METAL", (160, 160, 160), (304, 70, 420, 260)),
        ("PAPER", (245, 190, 60), (438, 70, 554, 260)),
        ("ORGANIC", (75, 180, 70), (572, 70, 686, 260)),
    ]
    for label, color, box in zones:
        draw.rectangle(box, fill=color, outline=(248, 250, 252), width=2)
        draw.text((box[0] + 10, box[3] + 14), label, fill=(241, 245, 249))
    return img


def build_category_chart(df: pd.DataFrame) -> alt.Chart:
    counts = df["Category"].value_counts().rename_axis("Category").reset_index(name="Count")
    domain = list(CATEGORY_HEX.keys())
    range_colors = [CATEGORY_HEX[k] for k in domain]

    bars = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=6, height=22)
        .encode(
            x=alt.X("Count:Q", title="Items", axis=alt.Axis(gridColor="rgba(255,255,255,0.08)", labelColor="#cbd5e1", titleColor="#e2e8f0")),
            y=alt.Y("Category:N", sort="-x", title=None, axis=alt.Axis(labelColor="#ffffff", labelFontWeight="bold")),
            color=alt.Color("Category:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=["Category", "Count"],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=6, color="#ffffff", fontWeight="bold").encode(
        text="Count:Q"
    )
    return (bars + labels).properties(height=195, background="transparent").configure_view(strokeWidth=0)


def build_confidence_chart(df: pd.DataFrame, threshold_pct: float) -> alt.Chart:
    df_plot = df.reset_index().rename(columns={"index": "Item"})
    df_plot["ItemLabel"] = df_plot.apply(lambda r: f"#{r['Item'] + 1} {r['Raw Label']}", axis=1)
    domain = list(CATEGORY_HEX.keys())
    range_colors = [CATEGORY_HEX[k] for k in domain]

    bars = (
        alt.Chart(df_plot)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("ItemLabel:N", sort=None, title=None, axis=alt.Axis(labelColor="#e2e8f0", labelAngle=-20)),
            y=alt.Y("Confidence:Q", scale=alt.Scale(domain=[0, 100]), title="Confidence (%)", axis=alt.Axis(gridColor="rgba(255,255,255,0.08)", labelColor="#cbd5e1")),
            color=alt.Color("Category:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=["ItemLabel", "Category", "Confidence"],
        )
    )
    rule = alt.Chart(pd.DataFrame({"y": [threshold_pct]})).mark_rule(
        color="#38bdf8", strokeDash=[5, 4], strokeWidth=2
    ).encode(y="y:Q")
    return (bars + rule).properties(height=195, background="transparent").configure_view(strokeWidth=0)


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


# --- Glass Hero Header ---
st.markdown(
    """
    <div class="glass-hero">
        <div>
            <p class="wb-title"><span class="wb-dot"></span>OptiSort Workbench</p>
            <p class="wb-sub">Simple, visual object detection &amp; material sorting powered by YOLOv8 and PyTorch</p>
        </div>
        <div class="wb-chips">
            <span class="wb-chip">YOLOv8n</span>
            <span class="wb-chip">YOLOv8-cls</span>
            <span class="wb-chip">ByteTrack</span>
            <span class="wb-chip">PyTorch</span>
            <span class="wb-chip">ONNX</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 3-Step Plain-English Glass Guide ---
st.markdown(
    """
    <div class="step-glass-grid">
        <div class="step-glass">
            <span class="step-badge" style="background:rgba(56,189,248,0.18); color:#7dd3fc;">1 · Choose Mode</span>
            <div class="step-title">Detect or Classify</div>
            <p class="step-text">Pick <b>Object Detection</b> to draw boxes around multiple items, or <b>Classification</b> for one whole image.</p>
        </div>
        <div class="step-glass">
            <span class="step-badge" style="background:rgba(168,85,247,0.18); color:#d8b4fe;">2 · Add Image</span>
            <div class="step-title">Upload or Snap</div>
            <p class="step-text">Drop any photo (bottles, cups, cans, fruit, books), use your camera, or preview the Calibration Card.</p>
        </div>
        <div class="step-glass">
            <span class="step-badge" style="background:rgba(16,185,129,0.18); color:#6ee7b7;">3 · Inspect &amp; Export</span>
            <div class="step-title">Charts, Crops &amp; Files</div>
            <p class="step-text">See category counts, confidence bars, cropped objects, and download PNG, JSON, or CSV reports.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Inline Control Toolbar ---
with st.container():
    t1, t2, t3, t4 = st.columns([1.4, 1.2, 1.2, 1.0])
    with t1:
        mode = st.selectbox(
            "Pipeline Mode",
            [
                "Object Detection (YOLOv8)",
                "Image Classification (YOLOv8-cls)",
                "Image Classification (PyTorch)",
            ],
            help="Choose Object Detection to find multiple items with boxes, or Classification to label the whole image.",
        )
    with t2:
        if mode == "Object Detection (YOLOv8)":
            model_path = st.text_input("Model Weights", value="yolov8n.pt", help="Path to YOLO .pt detection weights.")
        elif mode == "Image Classification (YOLOv8-cls)":
            cls_model_path = st.text_input("Model Weights", value="yolov8n-cls.pt", help="Path to YOLO .pt classification weights.")
        else:
            backbone = st.selectbox("PyTorch Backbone", SUPPORTED_BACKBONES, index=0)
    with t3:
        if mode == "Object Detection (YOLOv8)":
            confidence = st.slider("Confidence Filter", 0.10, 0.95, 0.35, 0.05, help="Hide detections below this confidence.")
        elif mode == "Image Classification (PyTorch)":
            weights_path = st.text_input("Custom .pth (optional)", value="")
        else:
            st.text_input("Input Size", value="224 × 224", disabled=True)
    with t4:
        if mode == "Object Detection (YOLOv8)":
            use_mapping = st.toggle("Group into Materials", value=True, help="Map COCO object names into Plastic, Glass, Metal, Paper, Organic.")
            use_two_stage = st.toggle("Two-Stage .pth", value=False, help="Run a custom PyTorch classifier on each detected box.")
        elif mode == "Image Classification (PyTorch)":
            indices_path = st.text_input("Class Indices", value="class_indices.json")

    if mode == "Object Detection (YOLOv8)" and use_two_stage:
        s1, s2, s3 = st.columns(3)
        crop_weights = s1.text_input("Crop Classifier (.pth)", value="")
        crop_backbone = s2.selectbox("Crop Backbone", SUPPORTED_BACKBONES, index=0)
        crop_indices = s3.text_input("Crop Indices JSON", value="class_indices.json")
    else:
        crop_weights, crop_backbone, crop_indices = "", "resnet34", "class_indices.json"

# --- Main Tabs ---
tab_vision, tab_batch, tab_lab = st.tabs(["🔬 Vision Workbench", "📦 Batch Processor", "📐 Models & CLI"])

with tab_vision:
    in_col1, in_col2 = st.columns([2.1, 1])
    with in_col1:
        input_mode = st.radio("Input Source", ["Upload Image", "Camera Snapshot", "Calibration Card"], horizontal=True)
    with in_col2:
        legend_html = "".join(
            f'<span class="cat-tag" style="background:{hx};">{cat}</span>'
            for cat, hx in CATEGORY_HEX.items()
        )
        st.markdown(legend_html, unsafe_allow_html=True)

    pil_image = None
    if input_mode == "Calibration Card":
        pil_image = make_sample_scene()
    elif input_mode == "Upload Image":
        up = st.file_uploader("Upload an image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
        if up is not None:
            pil_image = Image.open(up).convert("RGB")
    else:
        cam = st.camera_input("Capture frame")
        if cam is not None:
            pil_image = Image.open(cam).convert("RGB")

    if pil_image is None:
        st.info("Drop an image above (bottles, cups, cans, fruit, or books) or select **Calibration Card** to preview.")
        st.image(make_sample_scene(), caption="Material Color Spectrum Preview", use_container_width=True)
    else:
        if mode == "Object Detection (YOLOv8)":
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
            annotated_pil = Image.fromarray(cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB))

            available_cats = sorted({d.category for d in result.detections})
            selected_cats = st.multiselect("Filter Shown Categories", options=available_cats, default=available_cats)
            filtered_dets = [d for d in result.detections if d.category in selected_cats]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Items Found", len(filtered_dets))
            k2.metric("Categories", len({d.category for d in filtered_dets}))
            avg_conf = (sum(d.confidence for d in filtered_dets) / len(filtered_dets) * 100) if filtered_dets else 0.0
            k3.metric("Avg Confidence", f"{avg_conf:.1f}%")
            k4.metric("Speed", f"{result.inference_ms:.1f} ms")

            col_left, col_right = st.columns([1.4, 1])
            with col_left:
                compare = st.toggle("Compare Original vs. Annotated", value=False)
                if compare:
                    c_a, c_b = st.columns(2)
                    c_a.image(pil_image, caption="Original", use_container_width=True)
                    c_b.image(annotated_pil, caption="Annotated", use_container_width=True)
                else:
                    st.image(annotated_pil, caption="OptiSort Detection Output", use_container_width=True)

                d1, d2 = st.columns(2)
                d1.download_button(
                    "⬇️ Download PNG",
                    data=pil_to_png_bytes(annotated_pil),
                    file_name="optisort_output.png",
                    mime="image/png",
                    use_container_width=True,
                )
                payload = [
                    {
                        "category": d.category,
                        "raw_label": d.raw_label,
                        "confidence": round(d.confidence, 4),
                        "box": list(d.box),
                    }
                    for d in filtered_dets
                ]
                d2.download_button(
                    "⬇️ Download JSON",
                    data=json.dumps(payload, indent=2),
                    file_name="optisort_detections.json",
                    mime="application/json",
                    use_container_width=True,
                )

            with col_right:
                if not filtered_dets:
                    st.warning("No objects detected above the current confidence filter.")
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
                    st.markdown("**Category Counts**")
                    st.altair_chart(build_category_chart(df_dets), use_container_width=True)
                    st.markdown("**Confidence vs. Filter Line**")
                    st.altair_chart(build_confidence_chart(df_dets, confidence * 100), use_container_width=True)

            crops = extract_crops(pil_image, filtered_dets)
            if crops:
                st.subheader("Detected Object Crops")
                crop_cols = st.columns(min(4, len(crops)))
                for idx, (cat, conf, crop_img) in enumerate(crops):
                    crop_cols[idx % len(crop_cols)].image(
                        crop_img,
                        caption=f"{cat} · {conf:.0%}",
                        use_container_width=True,
                    )

        elif mode == "Image Classification (YOLOv8-cls)":
            yolo_cls = load_yolo_classifier(cls_model_path)
            pred = yolo_cls.predict(pil_image, top_k=5)

            c1, c2 = st.columns([1.3, 1])
            c1.image(pil_image, caption="Input Image", use_container_width=True)
            with c2:
                st.metric("Top Prediction", pred.top_label, f"{pred.top_confidence:.1%}")
                if pred.inference_ms > 0:
                    st.caption(f"Speed: {pred.inference_ms:.1f} ms")
                df_cls = pd.DataFrame(
                    [{"Label": lbl, "Probability (%)": round(p * 100, 1)} for lbl, p in pred.ranked]
                )
                chart = (
                    alt.Chart(df_cls)
                    .mark_bar(cornerRadiusEnd=5, color="#38bdf8")
                    .encode(
                        x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Label:N", sort="-x", title=None),
                        tooltip=["Label", "Probability (%)"],
                    )
                    .properties(height=210, background="transparent")
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(chart, use_container_width=True)

        else:
            class_indices = load_class_indices(indices_path)
            model, device = load_pytorch_classifier(backbone, len(class_indices), weights_path)
            ranked = predict_pil_image(model, pil_image, class_indices, device)

            c1, c2 = st.columns([1.3, 1])
            c1.image(pil_image, caption="Input Image", use_container_width=True)
            with c2:
                top_label, top_prob = ranked[0]
                st.metric("Top Prediction", top_label, f"{top_prob:.1%}")
                for label, prob in ranked:
                    st.progress(prob, text=f"{label}: {prob:.1%}")

with tab_batch:
    batch_files = st.file_uploader(
        "Upload multiple images to process together",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_upload",
    )
    if batch_files:
        if mode != "Object Detection (YOLOv8)":
            st.warning("Select `Object Detection (YOLOv8)` in the top toolbar to run batch processing.")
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
                progress.progress((idx + 1) / len(batch_files), text=f"{idx + 1}/{len(batch_files)} processed")

            if rows:
                df_batch = pd.DataFrame(rows)
                b1, b2, b3 = st.columns(3)
                b1.metric("Images", len(batch_files))
                b2.metric("Detections", len(df_batch))
                b3.metric("Top Category", df_batch["Category"].mode().iloc[0])
                st.altair_chart(build_category_chart(df_batch), use_container_width=True)
                st.dataframe(df_batch, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Download Batch CSV",
                    data=df_batch.to_csv(index=False).encode("utf-8"),
                    file_name="optisort_batch.csv",
                    mime="text/csv",
                )
            cols = st.columns(min(3, len(gallery)))
            for idx, (fname, img) in enumerate(gallery):
                cols[idx % len(cols)].image(img, caption=fname, use_container_width=True)

with tab_lab:
    c_m, c_c = st.columns(2)
    with c_m:
        st.subheader("Supported Models")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Model": "yolov8n.pt", "Task": "Detect / Track", "Input": "640×640", "Params": "3.2M"},
                    {"Model": "yolov8n-cls.pt", "Task": "YOLO Classify", "Input": "224×224", "Params": "2.7M"},
                    {"Model": "resnet34", "Task": "PyTorch Classify", "Input": "224×224", "Params": "21.8M"},
                    {"Model": "mobilenet_v3", "Task": "Edge Crop Classify", "Input": "224×224", "Params": "2.5M"},
                    {"Model": "efficientnet_b0", "Task": "Balanced Classify", "Input": "224×224", "Params": "5.3M"},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    with c_c:
        st.subheader("CLI Commands")
        st.code(
            "optisort predict --source image.jpg --save\n"
            "optisort track --source 0\n"
            "optisort classify --source image.jpg\n"
            "optisort val --data dataset/data.yaml\n"
            "optisort export --model yolov8n.pt --format onnx",
            language="powershell",
        )
