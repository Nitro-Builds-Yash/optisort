"""OptiSort — Simple, plain-English recyclable sorting UI for everyone."""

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
        background-color: #f8fafc;
        color: #0f172a;
    }
    .simple-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1rem 1.35rem;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .simple-title {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0;
    }
    .simple-sub {
        font-size: 0.92rem;
        color: #475569;
        margin: 0.15rem 0 0 0;
    }
    .summary-banner {
        padding: 0.85rem 1.1rem;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        color: #1e3a8a;
        font-weight: 600;
        font-size: 1rem;
        margin-bottom: 0.9rem;
    }
    .cat-chip {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        color: #ffffff;
        margin-right: 0.3rem;
        margin-bottom: 0.3rem;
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
    """Create a clear color-key sample image."""
    img = Image.new("RGB", (720, 320), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([14, 14, 706, 306], outline=(203, 213, 225), width=2)
    draw.text((30, 28), "RECYCLING COLOR GUIDE", fill=(15, 23, 42))
    zones = [
        ("PLASTIC", (235, 140, 40), (36, 66, 152, 244)),
        ("GLASS", (50, 200, 180), (170, 66, 286, 244)),
        ("METAL", (160, 160, 160), (304, 66, 420, 244)),
        ("PAPER", (245, 190, 60), (438, 66, 554, 244)),
        ("ORGANIC", (75, 180, 70), (572, 66, 686, 244)),
    ]
    for label, color, box in zones:
        draw.rectangle(box, fill=color, outline=(15, 23, 42), width=2)
        draw.text((box[0] + 10, box[3] + 14), label, fill=(51, 65, 85))
    return img


def build_category_chart(df: pd.DataFrame) -> alt.Chart:
    counts = df["Material"].value_counts().rename_axis("Material").reset_index(name="Count")
    domain = list(CATEGORY_HEX.keys())
    range_colors = [CATEGORY_HEX[k] for k in domain]

    bars = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4, height=22)
        .encode(
            x=alt.X("Count:Q", title="Items Found", axis=alt.Axis(gridColor="#e2e8f0", labelColor="#475569", titleColor="#334155")),
            y=alt.Y("Material:N", sort="-x", title=None, axis=alt.Axis(labelColor="#0f172a", labelFontWeight="bold")),
            color=alt.Color("Material:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=["Material", "Count"],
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


# --- Clean Plain-English Header ---
st.markdown(
    """
    <div class="simple-header">
        <div>
            <p class="simple-title">♻️ OptiSort</p>
            <p class="simple-sub">Drop any photo to automatically find, label, and sort recyclable items.</p>
        </div>
        <div>
            <span class="cat-chip" style="background:#eb8c28;">🧴 Plastic</span>
            <span class="cat-chip" style="background:#32c8b4;">🍾 Glass</span>
            <span class="cat-chip" style="background:#9ca3af;">🥫 Metal</span>
            <span class="cat-chip" style="background:#eab308;">📄 Paper</span>
            <span class="cat-chip" style="background:#4bb446;">🍎 Organic</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Split Layout: Simple Left Controls + Clear Right Results ---
left_rail, right_canvas = st.columns([1, 2.3], gap="large")

with left_rail:
    st.markdown("### 1. What do you want to do?")
    task = st.radio(
        "Task",
        [
            "Find & Sort Items",
            "Identify Main Item",
            "Show AI Heatmap",
            "Sort Multiple Photos",
        ],
        label_visibility="collapsed",
    )

    confidence = 0.35
    if task in ("Find & Sort Items", "Sort Multiple Photos"):
        confidence = st.slider(
            "Detection Strictness",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05,
            help="Higher values show only items the AI is very sure about.",
        )

    if task != "Sort Multiple Photos":
        st.markdown("### 2. Add a Photo")
        source_type = st.segmented_control(
            "Photo Source",
            ["Upload", "Camera", "Sample"],
            default="Upload",
            label_visibility="collapsed",
        )
        uploaded_single = None
        if source_type == "Upload":
            uploaded_single = st.file_uploader(
                "Upload a photo (JPG, PNG)",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
        elif source_type == "Camera":
            uploaded_single = st.camera_input("Take a photo")

    # Technical settings tucked cleanly out of the way
    with st.expander("⚙️ Advanced Settings (Optional)"):
        model_path = st.text_input("Detection Model", value="yolov8n.pt")
        cls_model_path = st.text_input("Classification Model", value="yolov8n-cls.pt")
        use_mapping = st.checkbox("Group items into recycling materials", value=True)
        use_two_stage = st.checkbox("Use custom PyTorch crop classifier (.pth)", value=False)
        backbone = st.selectbox("PyTorch Backbone", SUPPORTED_BACKBONES, index=0)
        weights_path = st.text_input("Custom Weights (.pth)", value="")
        indices_path = st.text_input("Class Labels JSON", value="class_indices.json")
        cam_method = st.selectbox("Heatmap Method", SUPPORTED_CAM_METHODS, index=0)

        crop_weights = weights_path if use_two_stage else ""
        crop_backbone = backbone
        crop_indices = indices_path

with right_canvas:
    if task == "Sort Multiple Photos":
        st.markdown("### Upload Multiple Photos")
        batch_files = st.file_uploader(
            "Select photos to sort together",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        if not batch_files:
            st.info("Select 2 or more photos above to see a combined sorting summary.")
        else:
            detector = load_detector(
                model_path,
                confidence,
                use_mapping,
                crop_weights,
                crop_backbone,
                crop_indices,
            )
            progress = st.progress(0, text="Sorting photos...")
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
                            "Photo": file.name,
                            "Material": d.category,
                            "Item": d.raw_label,
                            "Confidence (%)": round(d.confidence * 100, 1),
                        }
                    )
                progress.progress((idx + 1) / len(batch_files), text=f"Sorted {idx + 1} of {len(batch_files)} photos")

            if rows:
                df_batch = pd.DataFrame(rows)
                st.markdown(
                    f'<div class="summary-banner">Sorted {len(df_batch)} items across {len(batch_files)} photos. '
                    f'Most common material: {df_batch["Material"].mode().iloc[0]}.</div>',
                    unsafe_allow_html=True,
                )
                st.altair_chart(build_category_chart(df_batch), use_container_width=True)
                st.dataframe(df_batch, use_container_width=True, hide_index=True)
                st.download_button(
                    "Save Batch Report (CSV)",
                    data=df_batch.to_csv(index=False).encode("utf-8"),
                    file_name="optisort_batch.csv",
                    mime="text/csv",
                )
            else:
                st.warning("No items found above the current strictness level. Try lowering Detection Strictness on the left.")

            cols = st.columns(min(3, len(gallery)))
            for idx, (fname, img) in enumerate(gallery):
                cols[idx % len(cols)].image(img, caption=fname, use_container_width=True)

    else:
        pil_image = (
            make_sample_scene()
            if source_type == "Sample"
            else (Image.open(uploaded_single).convert("RGB") if uploaded_single is not None else None)
        )

        if pil_image is None:
            st.info("Upload a photo on the left (like a bottle, cup, can, fruit, or book) or click **Sample** to see how it works.")
            st.image(make_sample_scene(), caption="Recycling Color Guide", use_container_width=True)

        elif task == "Find & Sort Items":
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

            if result.detections:
                summary_parts = [f"{cnt} {CATEGORY_ICONS.get(cat, '')} {cat}" for cat, cnt in sorted(result.category_counts.items())]
                summary_text = f"Found {len(result.detections)} item(s): " + ", ".join(summary_parts)
            else:
                summary_text = "No items found yet. Try lowering Detection Strictness or uploading a photo with bottles, cups, or fruit."

            st.markdown(f'<div class="summary-banner">{summary_text}</div>', unsafe_allow_html=True)

            compare = st.toggle("Show Before & After Side-by-Side", value=False)
            if compare:
                c1, c2 = st.columns(2)
                c1.image(pil_image, caption="Original Photo", use_container_width=True)
                c2.image(annotated_pil, caption="Sorted Result", use_container_width=True)
            else:
                st.image(annotated_pil, caption="Sorted Result", use_container_width=True)

            if result.detections:
                df_dets = pd.DataFrame(
                    [
                        {
                            "Material": d.category,
                            "Item": d.raw_label,
                            "How Sure (%)": round(d.confidence * 100, 1),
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
                    st.markdown("**Close-Up of Found Items**")
                    c_cols = st.columns(min(6, len(crops)))
                    for idx, (cat, conf, crop_img) in enumerate(crops):
                        c_cols[idx % len(c_cols)].image(
                            crop_img,
                            caption=f"{CATEGORY_ICONS.get(cat, '')} {cat} ({conf:.0%})",
                            use_container_width=True,
                        )

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Save Image (PNG)",
                data=pil_to_png_bytes(annotated_pil),
                file_name="optisort_result.png",
                mime="image/png",
                use_container_width=True,
            )
            payload = [
                {
                    "material": d.category,
                    "item": d.raw_label,
                    "confidence": round(d.confidence, 4),
                    "box": list(d.box),
                }
                for d in result.detections
            ]
            dl2.download_button(
                "Save Report (JSON)",
                data=json.dumps(payload, indent=2),
                file_name="optisort_report.json",
                mime="application/json",
                use_container_width=True,
            )

        elif task == "Identify Main Item":
            yolo_cls = load_yolo_classifier(cls_model_path)
            pred = yolo_cls.predict(pil_image, top_k=5)
            st.markdown(
                f'<div class="summary-banner">Top match: <b>{pred.top_label}</b> ({pred.top_confidence:.1%} sure)</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns([1.2, 1])
            c1.image(pil_image, caption="Your Photo", use_container_width=True)
            with c2:
                st.markdown("**Top 5 Guesses**")
                for label, prob in pred.ranked:
                    st.progress(prob, text=f"{label}: {prob:.1%}")

        else:
            class_indices = load_class_indices(indices_path)
            model, device = load_pytorch_classifier(backbone, len(class_indices), weights_path)
            ranked = predict_pil_image(model, pil_image, class_indices, device)
            cam_img = generate_cam_overlay(model, backbone, pil_image, device, method=cam_method)

            st.markdown(
                f'<div class="summary-banner">Highlighted regions show where the AI focused to predict <b>{ranked[0][0]}</b> ({ranked[0][1]:.1%} sure).</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.image(pil_image, caption="Original Photo", use_container_width=True)
            c2.image(cam_img, caption=f"AI Focus Heatmap ({cam_method})", use_container_width=True)

            st.download_button(
                "Save Heatmap (PNG)",
                data=pil_to_png_bytes(cam_img),
                file_name="optisort_heatmap.png",
                mime="image/png",
            )
