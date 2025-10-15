from __future__ import annotations

import io
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from pistachio.calibration import detect_credit_card_mm_per_pixel
from pistachio.segmentation import SegmentationParams, segment_pistachios
from pistachio.estimation import WeightModel, estimate_weight

st.set_page_config(page_title="Pistachio Weight Estimator", layout="wide")

st.title("Pistachio Weight Estimator with Camera Calibration")

with st.sidebar:
    st.header("Inputs")
    src = st.radio("Source", ["Upload", "Camera"], index=0)
    show_debug = st.checkbox("Show debug overlays", True)

    st.subheader("Segmentation")
    min_area_px = st.slider("Min area (px)", 50, 5000, 200, step=10)
    max_area_px = st.slider("Max area (px)", 1000, 80000, 20000, step=100)
    morph_kernel = st.slider("Morph kernel", 3, 15, 5, step=2)
    use_otsu = st.checkbox("Use OTSU threshold", True)

    st.subheader("Weight Model")
    grams_per_count = st.number_input("Grams per pistachio (avg)", min_value=0.1, max_value=5.0, value=0.6, step=0.05)
    grams_per_mm2 = st.number_input("Grams per mm^2 (optional)", min_value=0.0, max_value=0.01, value=0.0, step=0.0001, format="%0.4f")
    grams_per_mm2_value: Optional[float] = grams_per_mm2 if grams_per_mm2 > 0 else None

    st.subheader("Calibration")
    st.caption("Place a credit card fully visible in frame for scale (85.6mm)")

if src == "Upload":
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if up is not None:
        image = np.array(Image.open(up).convert("RGB"))
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = None
else:
    cam_image = st.camera_input("Capture pistachios and a credit card for scale")
    if cam_image is not None:
        image = np.array(Image.open(cam_image).convert("RGB"))
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = None

col1, col2 = st.columns(2)

mm_per_pixel = None
segment_result = None
est = None

if image_bgr is not None:
    calib = detect_credit_card_mm_per_pixel(image_bgr)
    mm_per_pixel = calib.mm_per_pixel if calib.success else None

    params = SegmentationParams(
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        morph_kernel=morph_kernel,
        otsu=use_otsu,
    )
    segment_result = segment_pistachios(image_bgr, params)

    model = WeightModel(grams_per_count=grams_per_count, grams_per_mm2=grams_per_mm2_value)
    est = estimate_weight(segment_result, mm_per_pixel, model)

    with col1:
        st.subheader("Input")
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), channels="RGB")
        if mm_per_pixel:
            st.info(f"Calibration: {mm_per_pixel:.3f} mm/pixel (credit card)")
        else:
            st.warning("Calibration failed. Using count-only estimate.")

    with col2:
        st.subheader("Segmentation")
        overlay = image_bgr.copy()
        if segment_result.contours:
            cv2.drawContours(overlay, segment_result.contours, -1, (0, 255, 0), 2)
        st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), channels="RGB")

    st.subheader("Results")
    if est:
        st.metric("Count", est.count)
        st.metric("Estimated grams", f"{est.grams:.1f} g")
        st.metric("Estimated ounces", f"{est.ounces:.2f} oz")
        if est.total_area_mm2 is not None:
            st.caption(f"Total area: {est.total_area_mm2:.0f} mm²")

else:
    st.info("Upload or capture an image to begin.")

st.caption("This is a heuristic estimator. For better accuracy, calibrate with a known object (credit card) and fine-tune segmentation parameters.")
