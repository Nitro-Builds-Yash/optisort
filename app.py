"""OptiSort — Clean Light-Lab Split-Inspector UI."""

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
from optisort.explainability import SUPPORTED_CAM_METHODS, generate_cam_overlay
from optisort.runner import build_detector_from_options
from optisort.yolo_classifier import OptiSortYoloClassifier

st.set_page_config(
    page_title="OptiSort",
    page_icon="♻️",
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
        background-color: #f8fafc;
        color: #0f172a;
    }
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.85rem 1.25rem;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .topbar-brand {
        font-size: 1.35rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .topbar-meta {
        font-size: 0.85rem;
        color: #64748b;
        margin: 0;
    }
    .pill-tag {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 700;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        margin-left: 0.35rem;
    }
    .panel-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.85rem;
    }
    .cat-chip {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 5px;
        font-size: 0.74rem;
        font-weight: 700;
        color: #ffffff;
        margin-right: 0.25rem;
        margin-bottom: 0.25rem;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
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
    """Create a clean light-mode calibration & material color reference card."""
    img = Image.new("RGB", (720, 340), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 704, 324], outline=(203, 213, 225), width=2)
    draw.text((34, 30), "OPTISORT MATERIAL COLOR REFERENCE", fill=(15, 23, 42))
    zones = [
        ("PLASTIC", (235, 140, 40), (36, 70, 152, 260)),
        ("GLASS", (50, 200, 180), (170, 70, 286, 260)),
        ("METAL", (160, 160, 160), (304, 70, 420, 260)),
        ("PAPER", (245, 190, 60), (438, 70, 554, 260)),
        ("ORGANIC", (75, 180, 70), (572, 70, 686, 260)),
    ]
    for label, color, box in zones:
        draw.rectangle(box, fill=color, outline=(15, 23, 42), width=2)
        draw.text((box[0] + 10, box[3] + 14), label, fill=(51, 65, 85))
    return img


def build_category_chart(df: pd.DataFrame) -> alt.Chart:
    counts = df["Category"].value_counts().rename_axis("Category").reset_index(name="Count")
    domain = list(CATEGORY_HEX.keys())
    range_colors = [CATEGORY_HEX[k] for k in domain]

    bars = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4, height=20)
        .encode(
            x=alt.X("Count:Q", title="Count", axis=alt.Axis(gridColor="#e2e8f0", labelColor="#475569", titleColor="#334155")),
            y=alt.Y("Category:N", sort="-x", title=None, axis=alt.Axis(labelColor="#0f172a", labelFontWeight="bold")),
            color=alt.Color("Category:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=["Category", "Count"],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=6, color="#0f172a", fontWeight="bold").encode(
        text="Count:Q"
    )
    return (bars + labels).properties(height=180, background="#ffffff").configure_view(strokeWidth=0)


def extract_crops(pil_image: Image.Image, detections: List[Detection]) -> List[Tuple[str, float, Image.Image]]:
    crops = []
    w, h = pil_image.size
    for det in detections[:6]:
        x1, y1, x2, y2 = det.box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            crops.append((det.category, det.confidence, pil_image.crop((x1, y1, x2, y2))))
    return crops


# --- Minimal Top Bar ---
st.markdown(
    """
    <div class="topbar">
        <div>
            <p class="topbar-brand">♻️ OptiSort</p>
            <p class="topbar-meta">Recyclable Material Detection &amp; Classification Inspector</p>
        </div>
        <div>
            <span class="pill-tag">YOLOv8</span>
            <span class="pill-tag">ByteTrack</span>
            <span class="pill-tag">PyTorch</span>
            <span class="pill-tag">ONNX</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Split-Workspace Layout: Left Inspector Rail + Right Canvas ---
left_rail, right_canvas = st.columns([1, 2.35], gap="large")

with left_rail:
    st.markdown("**1. Workspace View**")
    workspace_view = st.segmented_control(
        "Workspace View",
        ["Single Image", "Batch Folder", "Models & CLI"],
        default="Single Image",
        label_visibility="collapsed",
    )

    st.markdown("**2. Detection / Classification Mode**")
    mode = st.selectbox(
        "Mode",
        [
            "Object Detection (YOLOv8)",
            "Image Classification (YOLOv8-cls)",
            "Image Classification (PyTorch)",
        ],
        label_visibility="collapsed",
    )

    confidence = 0.35
    if mode == "Object Detection (YOLOv8)":
        model_path = st.text_input("YOLO Weights", value="yolov8n.pt")
        confidence = st.slider("Confidence Threshold", 0.10, 0.95, 0.35, 0.05)
        use_mapping = st.toggle("Group into Material Categories", value=True)
        use_two_stage = st.toggle("Two-Stage Crop Classifier (.pth)", value=False)
        if use_two_stage:
            crop_weights = st.text_input("Crop Weights (.pth)", value="")
            crop_backbone = st.selectbox("Crop Backbone", SUPPORTED_BACKBONES, index=0)
            crop_indices = st.text_input("Crop Indices JSON", value="class_indices.json")
        else:
            crop_weights, crop_backbone, crop_indices = "", "resnet34", "class_indices.json"
    elif mode == "Image Classification (YOLOv8-cls)":
        cls_model_path = st.text_input("YOLO-cls Weights", value="yolov8n-cls.pt")
    else:
        backbone = st.selectbox("Backbone", SUPPORTED_BACKBONES, index=0)
        weights_path = st.text_input("Weights (.pth, optional)", value="")
        indices_path = st.text_input("Class Indices JSON", value="class_indices.json")
        show_cam = st.toggle("Grad-CAM Explainability", value=True)
        cam_method = st.selectbox("CAM Method", SUPPORTED_CAM_METHODS, index=0) if show_cam else "GradCAM"

    if workspace_view == "Single Image":
        st.markdown("**3. Input Image**")
        source_type = st.radio(
            "Source",
            ["Upload File", "Webcam Snapshot", "Sample Card"],
            horizontal=True,
            label_visibility="collapsed",
        )
        uploaded_single = None
        if source_type == "Upload File":
            uploaded_single = st.file_uploader(
                "Choose image",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
        elif source_type == "Webcam Snapshot":
            uploaded_single = st.camera_input("Snapshot")

    st.divider()
    st.caption("Material Color Key")
    st.markdown(
        "".join(f'<span class="cat-chip" style="background:{hx};">{cat}</span>' for cat, hx in CATEGORY_HEX.items()),
        unsafe_allow_html=True,
    )

with right_canvas:
    if workspace_view == "Single Image":
        pil_image = (
            make_sample_scene()
            if source_type == "Sample Card"
            else (Image.open(uploaded_single).convert("RGB") if uploaded_single is not None else None)
        )

        if pil_image is None:
            st.info("Upload an image on the left, take a webcam snapshot, or switch to **Sample Card** to preview.")
            st.image(make_sample_scene(), caption="Sample Material Color Reference", use_container_width=True)
        elif mode == "Object Detection (YOLOv8)":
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

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Items", len(result.detections))
            m2.metric("Categories", len(result.category_counts))
            avg_conf = (
                sum(d.confidence for d in result.detections) / len(result.detections) * 100
                if result.detections
                else 0.0
            )
            m3.metric("Avg Conf", f"{avg_conf:.1f}%")
            m4.metric("Latency", f"{result.inference_ms:.1f} ms")

            compare = st.toggle("Show Original Side-by-Side", value=False)
            if compare:
                c1, c2 = st.columns(2)
                c1.image(pil_image, caption="Original", use_container_width=True)
                c2.image(annotated_pil, caption="Detected", use_container_width=True)
            else:
                st.image(annotated_pil, caption="Detection Result", use_container_width=True)

            if result.detections:
                df_dets = pd.DataFrame(
                    [
                        {
                            "Category": d.category,
                            "Object": d.raw_label,
                            "Confidence (%)": round(d.confidence * 100, 1),
                        }
                        for d in result.detections
                    ]
                )
                r_chart, r_table = st.columns([1, 1.1])
                with r_chart:
                    st.altair_chart(build_category_chart(df_dets), use_container_width=True)
                with r_table:
                    st.dataframe(df_dets, use_container_width=True, hide_index=True)

                crops = extract_crops(pil_image, result.detections)
                if crops:
                    st.markdown("**Detected Crops**")
                    c_cols = st.columns(min(6, len(crops)))
                    for idx, (cat, conf, crop_img) in enumerate(crops):
                        c_cols[idx % len(c_cols)].image(crop_img, caption=f"{cat} ({conf:.0%})", use_container_width=True)

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download PNG",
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
                for d in result.detections
            ]
            dl2.download_button(
                "Download JSON",
                data=json.dumps(payload, indent=2),
                file_name="optisort_detections.json",
                mime="application/json",
                use_container_width=True,
            )

        elif mode == "Image Classification (YOLOv8-cls)":
            yolo_cls = load_yolo_classifier(cls_model_path)
            pred = yolo_cls.predict(pil_image, top_k=5)
            c1, c2 = st.columns([1.2, 1])
            c1.image(pil_image, caption="Input Image", use_container_width=True)
            with c2:
                st.metric("Top Class", pred.top_label, f"{pred.top_confidence:.1%}")
                df_cls = pd.DataFrame([{"Label": l, "Prob (%)": round(p * 100, 1)} for l, p in pred.ranked])
                st.dataframe(df_cls, use_container_width=True, hide_index=True)

        else:
            class_indices = load_class_indices(indices_path)
            model, device = load_pytorch_classifier(backbone, len(class_indices), weights_path)
            ranked = predict_pil_image(model, pil_image, class_indices, device)
            c1, c2 = st.columns([1.2, 1])
            with c1:
                if show_cam:
                    cam_img = generate_cam_overlay(model, backbone, pil_image, device, method=cam_method)
                    g_a, g_b = st.columns(2)
                    g_a.image(pil_image, caption="Input Image", use_container_width=True)
                    g_b.image(cam_img, caption=f"{cam_method} Heatmap", use_container_width=True)
                    st.download_button(
                        "Download Grad-CAM PNG",
                        data=pil_to_png_bytes(cam_img),
                        file_name="optisort_gradcam.png",
                        mime="image/png",
                        use_container_width=True,
                    )
                else:
                    st.image(pil_image, caption="Input Image", use_container_width=True)
            with c2:
                st.metric("Top Class", ranked[0][0], f"{ranked[0][1]:.1%}")
                for label, prob in ranked:
                    st.progress(prob, text=f"{label}: {prob:.1%}")

    elif workspace_view == "Batch Folder":
        batch_files = st.file_uploader(
            "Upload multiple images for batch sorting",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        if batch_files and mode == "Object Detection (YOLOv8)":
            detector = load_detector(
                model_path,
                confidence,
                use_mapping,
                crop_weights,
                crop_backbone,
                crop_indices,
            )
            progress = st.progress(0)
            rows: List[dict] = []
            gallery: List[tuple[str, Image.Image]] = []
            for idx, file in enumerate(batch_files):
                pil_img = Image.open(file).convert("RGB")
                bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                res = detector.predict(bgr)
                gallery.append((file.name, Image.fromarray(cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB))))
                for d in res.detections:
                    rows.append(
                        {
                            "Image": file.name,
                            "Category": d.category,
                            "Object": d.raw_label,
                            "Confidence (%)": round(d.confidence * 100, 1),
                        }
                    )
                progress.progress((idx + 1) / len(batch_files))

            if rows:
                df_batch = pd.DataFrame(rows)
                st.altair_chart(build_category_chart(df_batch), use_container_width=True)
                st.dataframe(df_batch, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Batch CSV",
                    data=df_batch.to_csv(index=False).encode("utf-8"),
                    file_name="optisort_batch.csv",
                    mime="text/csv",
                )
            cols = st.columns(min(3, len(gallery)))
            for idx, (fname, img) in enumerate(gallery):
                cols[idx % len(cols)].image(img, caption=fname, use_container_width=True)
        elif batch_files:
            st.warning("Select `Object Detection (YOLOv8)` in the left panel to run batch detection.")

    else:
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
        st.subheader("CLI Quickstart")
        st.code(
            "optisort predict --source image.jpg --save\n"
            "optisort track --source 0\n"
            "optisort classify --source image.jpg\n"
            "optisort val --data dataset/data.yaml\n"
            "optisort export --model yolov8n.pt --format onnx",
            language="powershell",
        )
