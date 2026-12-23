"""Streamlit web interface for the AI335L Smart Waste Detection and Sorting System."""

from __future__ import annotations

import html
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

CLASS_BADGE_STYLES = {
    "BIODEGRADABLE": ("rgba(34, 197, 94, 0.16)", "#4ade80", "rgba(34, 197, 94, 0.35)"),
    "CARDBOARD": ("rgba(249, 115, 22, 0.16)", "#fb923c", "rgba(249, 115, 22, 0.35)"),
    "GLASS": ("rgba(59, 130, 246, 0.16)", "#60a5fa", "rgba(59, 130, 246, 0.35)"),
    "METAL": ("rgba(168, 85, 247, 0.16)", "#c084fc", "rgba(168, 85, 247, 0.35)"),
    "PAPER": ("rgba(234, 179, 8, 0.16)", "#facc15", "rgba(234, 179, 8, 0.35)"),
    "PLASTIC": ("rgba(239, 68, 68, 0.16)", "#f87171", "rgba(239, 68, 68, 0.35)"),
}


def _inject_custom_styles() -> None:
    """Inject clean, dark-glassmorphic + soft-neumorphic CSS that works natively with Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Deep slate-emerald ambient background */
        .stApp {
            background:
                radial-gradient(circle at 12% 10%, rgba(16, 185, 129, 0.14), transparent 38%),
                radial-gradient(circle at 88% 15%, rgba(56, 189, 248, 0.10), transparent 36%),
                linear-gradient(160deg, #0b1117 0%, #111923 55%, #0d151c 100%);
            color: #e2e8f0;
        }

        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1200px;
        }

        /* Ensure readable light text across Streamlit elements */
        .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp span {
            color: #e2e8f0;
        }

        /* Sidebar glass surface */
        section[data-testid="stSidebar"] {
            background: rgba(15, 23, 34, 0.78) !important;
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        /* Hero glass banner */
        .hero-banner {
            background: rgba(255, 255, 255, 0.04);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 18px;
            padding: 1.35rem 1.65rem;
            margin-bottom: 1.2rem;
            box-shadow:
                0 12px 32px rgba(0, 0, 0, 0.35),
                inset 0 1px 0 rgba(255, 255, 255, 0.08);
        }

        .hero-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #34d399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.28);
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }

        .hero-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: clamp(1.45rem, 2.5vw, 1.95rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #f8fafc !important;
            margin: 0 0 0.35rem 0;
        }

        .hero-sub {
            font-size: 0.92rem;
            color: #94a3b8 !important;
            margin: 0 0 0.85rem 0;
        }

        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }

        .status-pill {
            font-size: 0.78rem;
            font-weight: 600;
            color: #cbd5e1 !important;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
        }

        /* Style native st.container(border=True) as glass + soft-neumorphic cards */
        [data-testid="stVerticalBlockBorderWrapper"] > div {
            background: rgba(255, 255, 255, 0.035) !important;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            border-radius: 16px !important;
            box-shadow:
                8px 8px 20px rgba(0, 0, 0, 0.35),
                -4px -4px 12px rgba(255, 255, 255, 0.025) !important;
        }

        /* Native st.metric styling */
        [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 0.75rem 1rem;
            box-shadow:
                5px 5px 14px rgba(0, 0, 0, 0.3),
                -3px -3px 10px rgba(255, 255, 255, 0.02);
        }

        [data-testid="stMetricLabel"] p {
            color: #94a3b8 !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        [data-testid="stMetricValue"] {
            color: #34d399 !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 700 !important;
        }

        /* Pill Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: rgba(255, 255, 255, 0.03);
            padding: 0.35rem;
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 1rem;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 0.45rem 1rem !important;
            font-weight: 600 !important;
            color: #94a3b8 !important;
            background: transparent !important;
            transition: all 0.2s ease !important;
        }

        .stTabs [data-baseweb="tab"]:hover {
            color: #f8fafc !important;
            background: rgba(255, 255, 255, 0.05) !important;
        }

        .stTabs [aria-selected="true"] {
            background: rgba(16, 185, 129, 0.16) !important;
            color: #34d399 !important;
            border: 1px solid rgba(16, 185, 129, 0.30) !important;
        }

        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Uploader dropzone */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(255, 255, 255, 0.03) !important;
            border: 1.5px dashed rgba(52, 211, 153, 0.35) !important;
            border-radius: 16px !important;
            transition: border-color 0.2s ease, background 0.2s ease;
        }

        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #34d399 !important;
            background: rgba(16, 185, 129, 0.06) !important;
        }

        /* Images */
        [data-testid="stImage"] img {
            border-radius: 12px;
        }

        /* Class badges in sidebar */
        .sidebar-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin: 0.35rem 0 0.8rem 0;
        }

        .sidebar-tag {
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            border: 1px solid;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading Ultralytics YOLOv8 detector...")
def get_cached_model(variant_key: str):
    """Load and cache the selected Ultralytics YOLOv8 model variant."""
    return load_trained_detector(variant_key=variant_key)


def _render_results(image: Image.Image, variant_key: str, conf_thr: float, iou_thr: float, image_size: int):
    """Run prediction on an image and display annotated image, counts & disposal guidance."""
    cfg = MODEL_VARIANTS[variant_key]
    ckpt_path = MODELS_DIR / cfg.checkpoint_filename
    if not ckpt_path.exists():
        st.error(
            f"Model weights not found at `{ckpt_path}`. "
            f"Train this variant first using `python -m src.train --variant {variant_key}` "
            "or place the downloaded `.pt` file into `models/`."
        )
        return

    try:
        model = get_cached_model(variant_key)
    except ImportError as exc:
        st.error(
            "Failed to load Ultralytics YOLOv8 in the current Python environment "
            f"(`{sys.executable}`).\n\n"
            "Install dependencies in your active environment:\n"
            "```powershell\n"
            "pip install -r requirements.txt\n"
            "streamlit run app/streamlit_app.py\n"
            "```\n"
            f"Details: `{exc}`"
        )
        return
    with st.spinner("Running waste object detection..."):
        result = predict_pil_image(
            model,
            image,
            image_size=image_size,
            conf_threshold=conf_thr,
            iou_threshold=iou_thr,
        )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)
    with col2:
        with st.container(border=True):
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

    top_conf = max(d.confidence for d in detections)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Objects Detected", len(detections))
    m2.metric("Waste Classes", len(result["guidance_by_class"]))
    m3.metric("Top Confidence", f"{top_conf:.1%}")
    m4.metric("Model", f"Variant {variant_key}")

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
    _inject_custom_styles()

    with st.sidebar:
        st.header("Detector Settings")
        variant_keys = list(MODEL_VARIANTS.keys())
        default_variant_idx = next(
            (
                idx
                for idx, key in enumerate(reversed(variant_keys))
                if (MODELS_DIR / MODEL_VARIANTS[key].checkpoint_filename).exists()
            ),
            None,
        )
        default_index = (len(variant_keys) - 1 - default_variant_idx) if default_variant_idx is not None else 0
        variant_key = st.selectbox(
            "Model Variant",
            options=variant_keys,
            index=default_index,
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
        image_size = st.selectbox("Inference Image Size", options=[416, 512, 640], index=1)

        st.divider()
        st.markdown("**Supported Waste Classes (6)**")
        tags_html = "".join(
            f'<span class="sidebar-tag" style="background:{CLASS_BADGE_STYLES[c][0]};'
            f'color:{CLASS_BADGE_STYLES[c][1]};border-color:{CLASS_BADGE_STYLES[c][2]};">{c}</span>'
            for c in CLASS_NAMES
        )
        st.markdown(f'<div class="sidebar-tags">{tags_html}</div>', unsafe_allow_html=True)
        st.info(DISPOSAL_DISCLAIMER)

    active_cfg = MODEL_VARIANTS[variant_key]
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">♻️ AI335L Deep Learning Lab</div>
            <h1 class="hero-title">Smart Waste Detection &amp; Sorting System</h1>
            <p class="hero-sub">Ultralytics YOLOv8 multi-object waste detector with instant recycling &amp; disposal guidance.</p>
            <div class="pill-row">
                <span class="status-pill">{html.escape(active_cfg.display_name)}</span>
                <span class="status-pill">{image_size}×{image_size}px</span>
                <span class="status-pill">Conf ≥ {conf_thr:.2f}</span>
                <span class="status-pill">IoU {iou_thr:.2f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
