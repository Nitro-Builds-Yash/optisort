"""Streamlit web demo for OptiSort (Ultralytics YOLOv8 + PyTorch Classification)."""

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from optisort.classification.engine import load_class_indices, predict_pil_image
from optisort.classification.model import SUPPORTED_BACKBONES, build_classifier
from optisort.detector import OptiSortDetector
from optisort.runner import build_detector_from_options
from optisort.yolo_classifier import OptiSortYoloClassifier

st.set_page_config(page_title="OptiSort", page_icon="♻️", layout="wide")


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
    model = build_classifier(backbone=backbone, num_classes=num_classes, pretrained=use_pretrained).to(device)
    if weights_path and Path(weights_path).is_file():
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    return model, device


st.title("OptiSort — Recyclable Material Detector & Classifier")
st.write(
    "Powered by **Ultralytics YOLOv8** (Detection, ByteTrack Tracking, YOLOv8-cls) and **PyTorch** classification."
)

with st.sidebar:
    st.header("Pipeline Mode")
    mode = st.radio(
        "Choose Mode",
        [
            "Object Detection (YOLOv8)",
            "Image Classification (YOLOv8-cls)",
            "Image Classification (PyTorch)",
        ],
    )

    if mode == "Object Detection (YOLOv8)":
        model_path = st.text_input("YOLO Detection Weights", value="yolov8n.pt")
        confidence = st.slider("Confidence Threshold", min_value=0.1, max_value=0.95, value=0.35, step=0.05)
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

input_mode = st.radio("Input Source", ["Upload Image", "Camera Snapshot"], horizontal=True)

uploaded = (
    st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
    if input_mode == "Upload Image"
    else st.camera_input("Take a snapshot")
)

if uploaded is not None:
    pil_image = Image.open(uploaded).convert("RGB")

    if mode == "Object Detection (YOLOv8)":
        image_rgb = np.array(pil_image)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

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

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(annotated_rgb, caption="Detected & Classified Items", use_container_width=True)

        with col2:
            st.subheader("Sorting Summary")
            if result.inference_ms > 0:
                st.caption(f"Inference time: {result.inference_ms:.1f} ms")
            if not result.detections:
                st.info("No items detected above the current confidence threshold.")
            else:
                for category, count in sorted(result.category_counts.items()):
                    st.metric(label=category, value=count)

                st.divider()
                st.subheader("Detections")
                for idx, det in enumerate(result.detections, start=1):
                    st.write(f"**{idx}. {det.category}** (`{det.raw_label}`) — {det.confidence:.0%}")

    elif mode == "Image Classification (YOLOv8-cls)":
        yolo_cls = load_yolo_classifier(cls_model_path)
        pred = yolo_cls.predict(pil_image, top_k=5)

        col1, col2 = st.columns([1.5, 1])
        with col1:
            st.image(pil_image, caption="Input Image", use_container_width=True)
        with col2:
            st.metric(
                label="Top Prediction (YOLOv8-cls)",
                value=pred.top_label,
                delta=f"{pred.top_confidence:.1%} confidence",
            )
            if pred.inference_ms > 0:
                st.caption(f"Inference time: {pred.inference_ms:.1f} ms")
            st.subheader("Top-5 Probabilities")
            for label, prob in pred.ranked:
                st.progress(prob, text=f"{label}: {prob:.1%}")

    else:
        class_indices = load_class_indices(indices_path)
        model, device = load_pytorch_classifier(backbone, len(class_indices), weights_path)
        ranked = predict_pil_image(model, pil_image, class_indices, device)

        col1, col2 = st.columns([1.5, 1])
        with col1:
            st.image(pil_image, caption="Input Image", use_container_width=True)
        with col2:
            top_label, top_prob = ranked[0]
            st.metric(label="Top Prediction", value=top_label, delta=f"{top_prob:.1%} confidence")
            st.subheader("Class Probabilities")
            for label, prob in ranked:
                st.progress(prob, text=f"{label}: {prob:.1%}")
            if not (weights_path and Path(weights_path).is_file()):
                st.caption(
                    "Note: No trained .pth weights loaded; using untrained classification head on ImageNet backbone. "
                    "Train with `train_classifier.py` for accurate waste predictions."
                )
