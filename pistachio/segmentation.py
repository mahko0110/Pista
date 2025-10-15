from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass

@dataclass
class SegmentationParams:
    min_area_px: int = 200
    max_area_px: int = 20000
    morph_kernel: int = 5
    otsu: bool = True

@dataclass
class SegmentResult:
    mask: np.ndarray
    contours: list


def segment_pistachios(image_bgr: np.ndarray, params: SegmentationParams) -> SegmentResult:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image")

    img = image_bgr.copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Broad range to capture pistachio shells (light colors). This is heuristic.
    # Users can refine with morphology and size filters.
    v = hsv[:, :, 2]
    if params.otsu:
        _, th = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, th = cv2.threshold(v, 180, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.morph_kernel, params.morph_kernel))
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    filtered = []
    mask = np.zeros_like(closed)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < params.min_area_px or area > params.max_area_px:
            continue
        filtered.append(cnt)
        cv2.drawContours(mask, [cnt], -1, 255, thickness=-1)

    return SegmentResult(mask=mask, contours=filtered)
