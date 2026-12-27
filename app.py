"""Advanced Streamlit web interface for OptiSort."""

import io
import json
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from optisort.categories import CATEGORY_COLORS_BGR
from optisort.classification.engine import load_class_indices, predict_pil_image
from optisort.classification.model import SUPPORTED_BACKBONES, build_classifier
from optisort.detector import OptiSortDetector
from optisort.runner import build_detector_from_options
from optisort.yolo_classifier import OptiSortYoloClassifier

st.set_page_config(
    page_title="OptiSort Studio",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .optisort-hero {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        color: #ffffff;
        margin-bottom: 1.25rem;
    }
    .optisort-hero h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .optisort-hero p {
        margin: 0.35rem 0 0 0;
        opacity: 0.9;
        font-size: 0.98rem;
    }
    .category-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #ffffff;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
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


def render_category_legend() -> None:
    pills = []
    for category, (b, g, r) in CATEGORY_COLORS_BGR.items():
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        pills.append(
            f'<span class="category-pill" style="background:{hex_color};">{category}</span>'
        )
    st.markdown("".join(pills), unsafe_allow_html=True)


st.markdown(
    """
    <div class="optisort-hero">
        <h1>♻️ OptiSort Studio</h1>
        <p>Real-time recyclable material detection, classification, batch analytics, and export powered by Ultralytics YOLOv8 & PyTorch.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Pipeline Settings")
    mode = st.radio(
        "Active Pipeline",
        [
            "Object Detection (YOLOv8)",
            "Image Classification (YOLOv8-cls)",
            "Image Classification (PyTorch)",
        ],
    )

    if mode == "Object Detection (YOLOv8)":
        model_path = st.text_input("YOLO Detection Weights", value="yolov8n.pt")
        confidence = st.slider("Confidence Threshold", 0.10, 0.95, 0.35, 0.05)
        use_mapping = st.checkbox("Map COCO labels to recycling categories", value=True)
        use_two_stage = st.checkbox("Enable Two-Stage Crop Classifier (.pth)", value=False)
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
    st.caption("Category Color Legend")
    render_category_legend()

tab_single, tab_batch, tab_info = st.tabs(
    ["🔍 Single Image / Camera", "📦 Batch Processing", "⚙️ Pipeline & CLI Info"]
)

with tab_single:
    input_mode = st.radio("Input Source", ["Upload Image", "Camera Snapshot"], horizontal=True)
    uploaded = (
        st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"], key="single_upload")
        if input_mode == "Upload Image"
        else st.camera_input("Take a snapshot")
    )

    if uploaded is not None:
        pil_image = Image.open(uploaded).convert("RGB")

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
            annotated_rgb = cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB)
            annotated_pil = Image.fromarray(annotated_rgb)

            available_cats = sorted({d.category for d in result.detections})
            selected_cats = st.multiselect(
                "Filter Displayed Categories",
                options=available_cats,
                default=available_cats,
            )
            filtered_dets = [d for d in result.detections if d.category in selected_cats]

            k1, k2, k3 = st.columns(3)
            k1.metric("Items Detected", len(filtered_dets))
            k2.metric("Unique Categories", len({d.category for d in filtered_dets}))
            k3.metric("Inference Speed", f"{result.inference_ms:.1f} ms")

            col1, col2 = st.columns([1.6, 1])
            with col1:
                show_compare = st.checkbox("Show Original Side-by-Side", value=False)
                if show_compare:
                    c_orig, c_ann = st.columns(2)
                    c_orig.image(pil_image, caption="Original", use_container_width=True)
                    c_ann.image(annotated_pil, caption="OptiSort Output", use_container_width=True)
                else:
                    st.image(annotated_pil, caption="Detected & Classified Items", use_container_width=True)

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "⬇️ Download Annotated Image",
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
                    "⬇️ Download JSON Report",
                    data=json.dumps(report_payload, indent=2),
                    file_name="optisort_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

            with col2:
                st.subheader("Category Breakdown")
                if not filtered_dets:
                    st.info("No items match the current filter/threshold.")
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
                    counts_df = df_dets["Category"].value_counts().rename_axis("Category").reset_index(name="Count")
                    st.bar_chart(counts_df.set_index("Category"))
                    st.dataframe(df_dets, use_container_width=True, hide_index=True)

        elif mode == "Image Classification (YOLOv8-cls)":
            yolo_cls = load_yolo_classifier(cls_model_path)
            pred = yolo_cls.predict(pil_image, top_k=5)

            col1, col2 = st.columns([1.4, 1])
            with col1:
                st.image(pil_image, caption="Input Image", use_container_width=True)
            with col2:
                st.metric("Top Prediction", pred.top_label, delta=f"{pred.top_confidence:.1%}")
                if pred.inference_ms > 0:
                    st.caption(f"Inference time: {pred.inference_ms:.1f} ms")
                for label, prob in pred.ranked:
                    st.progress(prob, text=f"{label}: {prob:.1%}")

        else:
            class_indices = load_class_indices(indices_path)
            model, device = load_pytorch_classifier(backbone, len(class_indices), weights_path)
            ranked = predict_pil_image(model, pil_image, class_indices, device)

            col1, col2 = st.columns([1.4, 1])
            with col1:
                st.image(pil_image, caption="Input Image", use_container_width=True)
            with col2:
                top_label, top_prob = ranked[0]
                st.metric("Top Prediction", top_label, delta=f"{top_prob:.1%}")
                for label, prob in ranked:
                    st.progress(prob, text=f"{label}: {prob:.1%}")
                if not (weights_path and Path(weights_path).is_file()):
                    st.caption(
                        "No trained `.pth` weights loaded; using ImageNet backbone with untrained head."
                    )

with tab_batch:
    st.subheader("Batch Image Processing")
    batch_files = st.file_uploader(
        "Upload multiple images for sorting analytics",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if batch_files:
        if mode != "Object Detection (YOLOv8)":
            st.warning("Switch **Active Pipeline** in the sidebar to `Object Detection (YOLOv8)` to run batch detection.")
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
                            "Confidence (%)": round(d.confidence * 100, 1),
                        }
                    )
                progress.progress((idx + 1) / len(batch_files), text=f"Processed {idx + 1}/{len(batch_files)} images")

            if rows:
                df_batch = pd.DataFrame(rows)
                b1, b2, b3 = st.columns(3)
                b1.metric("Images Processed", len(batch_files))
                b2.metric("Total Items Found", len(df_batch))
                b3.metric("Top Category", df_batch["Category"].mode().iloc[0])

                st.bar_chart(df_batch["Category"].value_counts())
                st.dataframe(df_batch, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Download Batch CSV Report",
                    data=df_batch.to_csv(index=False).encode("utf-8"),
                    file_name="optisort_batch_report.csv",
                    mime="text/csv",
                )
            else:
                st.info("No objects detected across the uploaded batch.")

            st.subheader("Annotated Gallery")
            cols = st.columns(min(3, len(gallery)))
            for idx, (fname, img) in enumerate(gallery):
                cols[idx % len(cols)].image(img, caption=fname, use_container_width=True)

with tab_info:
    st.subheader("Quick CLI & SDK Reference")
    st.code(
        """# Detect on an image
optisort predict --source path/to/image.jpg --save

# Live webcam with ByteTrack object tracking
optisort track --source 0

# Classify with YOLOv8-cls
optisort classify --model yolov8n-cls.pt --source path/to/image.jpg

# Validate & export to ONNX
optisort val --model yolov8n.pt --data dataset/data.yaml
optisort export --model yolov8n.pt --format onnx""",
        language="powershell",
    )
