from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np
import cv2

from .segmentation import SegmentResult

@dataclass
class WeightModel:
    # grams per pistachio, average; or use area to grams coefficient
    grams_per_count: float = 0.6  # rough average per nut (without shell varies)
    grams_per_mm2: float | None = None  # if provided, area-based estimation overrides count-only

@dataclass
class EstimationResult:
    count: int
    total_area_px: float
    total_area_mm2: float | None
    grams: float
    ounces: float


def estimate_weight(segment: SegmentResult, mm_per_pixel: float | None, model: WeightModel) -> EstimationResult:
    count = len(segment.contours)
    total_area_px = float(sum(cv2.contourArea(c) for c in segment.contours))

    total_area_mm2 = None
    grams_from_area = None
    if mm_per_pixel and mm_per_pixel > 0 and model.grams_per_mm2:
        mm2_per_pixel = (mm_per_pixel ** 2)
        total_area_mm2 = total_area_px * mm2_per_pixel
        grams_from_area = total_area_mm2 * model.grams_per_mm2

    grams_from_count = count * model.grams_per_count

    grams = grams_from_area if grams_from_area is not None else grams_from_count
    ounces = grams / 28.3495

    return EstimationResult(
        count=count,
        total_area_px=total_area_px,
        total_area_mm2=total_area_mm2,
        grams=grams,
        ounces=ounces,
    )
