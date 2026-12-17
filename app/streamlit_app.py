"""Streamlit web interface for the AI335L Smart Waste Detection and Sorting System."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_NAMES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_IOU_THRESHOLD,
    MODEL_VARIANTS,
    MODELS_DIR,
)
from src.predict import load_trained_detector, predict_pil_image
from src.recycling_rules import DISPOSAL_DISCLAIMER, RECYCLING_RULE_TABLE


@st.cache_resource(show_spinner="Loading TensorFlow / KerasCV YOLOv8 detector...")
def get_cached_model(variant_key: str, conf_thr: float, iou_thr: float):
    """Load and cache the selected model variant with current NMS thresholds."""
    return load_trained_detector(
        variant_key=variant_key,
        conf_threshold=conf_thr,
        iou_threshold=iou_thr,
    )


def _render_results(image: Image.Image, variant_key: str, conf_thr: float, iou_thr: float, image_size: int):
    """Run prediction on an image and display annotated image, counts & disposal guidance."""
    cfg = MODEL_VARIANTS[variant_key]
    ckpt_path = MODELS_DIR / cfg.checkpoint_filename
    if not ckpt_path.exists():
        st.error(
            f"Model weights not found at `{ckpt_path}`. "
            f"Train this variant first using `python -m src.train --variant {variant_key}` "
            "or place the downloaded `.weights.h5` file into `models/`."
        )
        return

    try:
        model = get_cached_model(variant_key, conf_thr, iou_thr)
    except ImportError as exc:
        st.error(
            "Failed to load KerasCV in the current Python environment "
            f"(`{sys.executable}`).\n\n"
            "You likely launched Streamlit from the `base` environment instead of `smart_waste`.\n\n"
            "Run instead:\n"
            "```powershell\n"
            "conda activate smart_waste\n"
            "streamlit run app/streamlit_app.py\n"
            "```\n"
            f"Details: `{exc}`"
        )
        return
    with st.spinner("Running waste object detection..."):
        result = predict_pil_image(model, image, image_size=image_size)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("Detected Waste Items")
        st.image(result["annotated_image"], use_container_width=True)

    detections = result["detections"]
    if not detections:
        st.warning(
            "No waste objects detected above the current confidence threshold. "
            "Try lowering the confidence slider in the sidebar, improving lighting, "
            "or checking whether the item belongs to one of the 6 supported classes."
        )
        return

    st.success(f"Detected **{len(detections)}** object(s) across **{len(result['guidance_by_class'])}** class(es).")

    det_rows = [
        {
            "Item #": idx + 1,
            "Predicted Class": d.class_name,
            "Confidence": round(d.confidence, 3),
            "Box (x1, y1, x2, y2)": str(d.box_xyxy),
        }
        for idx, d in enumerate(detections)
    ]
    st.subheader("Individual Detections")
    st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

    guidance_rows = [
        {
            "Category": cls,
            "Count": info["count"],
            "Disposal Stream": info["stream"],
            "Suggested Bin": info["bin_color"],
            "Recommended Action": info["action"],
            "Notes": info["notes"],
        }
        for cls, info in result["guidance_by_class"].items()
    ]
    st.subheader("Per-Class Counts & Recycling Guidance")
    st.dataframe(pd.DataFrame(guidance_rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="AI335L Smart Waste Detection & Sorting",
        page_icon="♻️",
        layout="wide",
    )

    st.title("♻️ AI-Based Smart Waste Detection & Sorting System")
    st.caption(
        "AI335L Deep Learning Lab Project | TensorFlow + KerasCV YOLOv8 Multi-Object Detector"
    )

    with st.sidebar:
        st.header("Detector Settings")
        variant_key = st.selectbox(
            "Model Variant",
            options=list(MODEL_VARIANTS.keys()),
            format_func=lambda k: MODEL_VARIANTS[k].display_name,
        )
        conf_thr = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=DEFAULT_CONFIDENCE_THRESHOLD,
            step=0.05,
        )
        iou_thr = st.slider(
            "NMS IoU Threshold",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_IOU_THRESHOLD,
            step=0.05,
        )
        image_size = st.selectbox("Inference Image Size", options=[416, 512, 640], index=0)

        st.divider()
        st.markdown("**Supported Waste Classes (6)**")
        st.write(", ".join(CLASS_NAMES))
        st.info(DISPOSAL_DISCLAIMER)

    tab_upload, tab_camera, tab_rules = st.tabs(
        ["📤 Upload Image", "📷 Live Camera (Optional)", "📋 Recycling Rule Table"]
    )

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a JPG or PNG waste image",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded is not None:
            try:
                pil_img = Image.open(uploaded)
                pil_img.load()
            except (UnidentifiedImageError, OSError):
                st.error("Invalid or corrupted image file. Please upload a valid JPG or PNG image.")
            else:
                _render_results(pil_img, variant_key, conf_thr, iou_thr, image_size)
        else:
            st.info("Upload an unseen JPG or PNG image above to detect waste items and get disposal guidance.")

    with tab_camera:
        st.write("Optional stretch feature: capture a single frame from your webcam for inference.")
        cam_file = st.camera_input("Capture waste image")
        if cam_file is not None:
            try:
                cam_img = Image.open(cam_file)
                cam_img.load()
                _render_results(cam_img, variant_key, conf_thr, iou_thr, image_size)
            except (UnidentifiedImageError, OSError):
                st.error("Could not decode camera image.")

    with tab_rules:
        st.subheader("Transparent Class-to-Disposal Mapping")
        rules_df = pd.DataFrame(
            [
                {
                    "Class": r.class_name,
                    "Disposal Stream": r.stream,
                    "Suggested Bin": r.bin_color,
                    "Action": r.action,
                    "Notes": r.notes,
                }
                for r in RECYCLING_RULE_TABLE.values()
            ]
        )
        st.dataframe(rules_df, use_container_width=True, hide_index=True)
        st.caption(DISPOSAL_DISCLAIMER)


if __name__ == "__main__":
    main()
