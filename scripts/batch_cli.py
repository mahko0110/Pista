from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pistachio.calibration import detect_credit_card_mm_per_pixel
from pistachio.segmentation import SegmentationParams, segment_pistachios
from pistachio.estimation import WeightModel, estimate_weight


def process_image(path: Path, params: SegmentationParams, model: WeightModel):
    image = np.array(Image.open(path).convert("RGB"))
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    calib = detect_credit_card_mm_per_pixel(image_bgr)
    mm_per_pixel = calib.mm_per_pixel if calib.success else None
    seg = segment_pistachios(image_bgr, params)
    est = estimate_weight(seg, mm_per_pixel, model)
    return {
        "file": str(path),
        "count": est.count,
        "grams": est.grams,
        "ounces": est.ounces,
        "mm_per_pixel": mm_per_pixel,
        "total_area_px": est.total_area_px,
        "total_area_mm2": est.total_area_mm2,
    }


def main():
    p = argparse.ArgumentParser(description="Batch pistachio weight estimator")
    p.add_argument("input", type=str, help="Image file or directory")
    p.add_argument("--min-area", type=int, default=200)
    p.add_argument("--max-area", type=int, default=20000)
    p.add_argument("--morph-kernel", type=int, default=5)
    p.add_argument("--grams-per-count", type=float, default=0.6)
    p.add_argument("--grams-per-mm2", type=float, default=0.0)
    args = p.parse_args()

    params = SegmentationParams(
        min_area_px=args.min_area,
        max_area_px=args.max_area,
        morph_kernel=args.morph_kernel,
        otsu=True,
    )
    grams_per_mm2 = args.grams_per_mm2 if args.grams_per_mm2 > 0 else None
    model = WeightModel(grams_per_count=args.grams_per_count, grams_per_mm2=grams_per_mm2)

    input_path = Path(args.input)
    files = []
    if input_path.is_dir():
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            files.extend(input_path.glob(ext))
        files = sorted(files)
    else:
        files = [input_path]

    results = [process_image(f, params, model) for f in files]
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
