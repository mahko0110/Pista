from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import cv2

# Standard credit card size in millimeters (ISO/IEC 7810 ID-1)
CREDIT_CARD_WIDTH_MM = 85.60
CREDIT_CARD_HEIGHT_MM = 53.98

@dataclass
class CalibrationResult:
    mm_per_pixel: float
    card_contour: np.ndarray | None
    success: bool
    message: str


def detect_credit_card_mm_per_pixel(image_bgr: np.ndarray) -> CalibrationResult:
    """Estimate mm-per-pixel using detected credit card as reference.

    Strategy:
    - Convert to grayscale, blur, Canny
    - Find contours, approximate polygons; look for a quadrilateral with plausible aspect ratio
    - Compute its width in pixels along the longer side, derive mm/pixel using known 85.6mm side
    """
    if image_bgr is None or image_bgr.size == 0:
        return CalibrationResult(0.0, None, False, "Empty image")

    img = image_bgr.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return CalibrationResult(0.0, None, False, "No contours found")

    best = None
    best_score = -1.0

    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4:
            continue
        area = cv2.contourArea(approx)
        if area < 5000:
            continue
        rect = cv2.minAreaRect(approx)
        (cx, cy), (w, h), angle = rect
        if w <= 0 or h <= 0:
            continue
        long_side = max(w, h)
        short_side = min(w, h)
        aspect = long_side / short_side if short_side > 0 else 0
        # Credit card aspect ratio ~ 85.6 / 53.98 ≈ 1.586
        if not (1.4 <= aspect <= 1.8):
            continue
        # Score by area and closeness to aspect
        score = area * (1.0 - abs(aspect - (CREDIT_CARD_WIDTH_MM / CREDIT_CARD_HEIGHT_MM)))
        if score > best_score:
            best_score = score
            best = approx

    if best is None:
        return CalibrationResult(0.0, None, False, "No plausible credit card found")

    rect = cv2.minAreaRect(best)
    (cx, cy), (w, h), angle = rect
    long_side_px = max(w, h)
    if long_side_px <= 1:
        return CalibrationResult(0.0, best, False, "Detected card too small")

    mm_per_pixel = CREDIT_CARD_WIDTH_MM / float(long_side_px)
    return CalibrationResult(mm_per_pixel=mm_per_pixel, card_contour=best, success=True, message="ok")
