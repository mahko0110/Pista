#!/usr/bin/env python3
import argparse
import os
import time
from typing import List, Tuple, Optional

import cv2
import numpy as np


OZ_IN_GRAMS = 28.349523125


def compute_ounce_grade(nuts_count: int, sample_weight_g: float) -> Tuple[float, str]:
    """Compute count-per-ounce and map to common pistachio ounce grade.

    Returns (count_per_ounce, label). Label like "22-24"; if out of bounds then "<18" or ">36".
    """
    if sample_weight_g <= 0:
        raise ValueError("sample_weight_g must be > 0")
    count_per_ounce = (nuts_count * OZ_IN_GRAMS) / sample_weight_g

    # Common commercial ounce ranges
    bins: List[Tuple[int, int]] = [
        (16, 18), (18, 20), (20, 22), (22, 24), (24, 26), (26, 28), (28, 30), (30, 32), (32, 34), (34, 36)
    ]

    label = None
    for low, high in bins:
        if low <= count_per_ounce < high:
            label = f"{low}-{high}"
            break
    if label is None:
        if count_per_ounce < bins[0][0]:
            label = f"<{bins[0][0]}"
        else:
            label = f">{bins[-1][1]}"

    return count_per_ounce, label


def threshold_image(gray: np.ndarray, background: str, kernel_size: int) -> np.ndarray:
    """Otsu threshold + morphology. background: 'dark' or 'light'."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    blur = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    flag = cv2.THRESH_BINARY if background == 'dark' else cv2.THRESH_BINARY_INV
    _, binary = cv2.threshold(blur, 0, 255, flag | cv2.THRESH_OTSU)
    k = max(3, kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    return closed


def filter_contours(
    contours: List[np.ndarray],
    min_area: float,
    max_area: float,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
) -> List[np.ndarray]:
    """Filter by area and aspect ratio from minAreaRect."""
    kept: List[np.ndarray] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        rect = cv2.minAreaRect(c)
        (w, h) = rect[1]
        if w == 0 or h == 0:
            continue
        ar = max(w, h) / min(w, h)
        if ar < min_aspect_ratio or ar > max_aspect_ratio:
            continue
        kept.append(c)
    return kept


def segment_and_count(
    bgr: np.ndarray,
    background: str = 'dark',
    min_area: float = 300.0,
    max_area: float = 50000.0,
    min_aspect_ratio: float = 1.2,
    max_aspect_ratio: float = 5.0,
    kernel_size: int = 5,
) -> Tuple[int, np.ndarray, np.ndarray, List[np.ndarray]]:
    """Return (count, annotated_bgr, mask, kept_contours)."""
    image = bgr.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = threshold_image(gray, background=background, kernel_size=kernel_size)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # If nothing found, relax morphology slightly
    if len(contours) == 0 and kernel_size > 3:
        mask = threshold_image(gray, background=background, kernel_size=max(3, kernel_size - 2))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    kept = filter_contours(contours, min_area, max_area, min_aspect_ratio, max_aspect_ratio)

    annotated = image.copy()
    cv2.drawContours(annotated, kept, -1, (0, 255, 0), 2)

    for c in kept:
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        box = np.intp(box)
        cv2.polylines(annotated, [box], True, (0, 200, 255), 2)

    return len(kept), annotated, mask, kept


def try_draw_farsi(
    bgr: np.ndarray,
    text: str,
    org: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 255, 0),
    font_path: Optional[str] = None,
    font_size: int = 28,
) -> np.ndarray:
    """Best-effort Farsi text rendering using PIL if available.

    Falls back to cv2.putText (ASCII) if shaping/font isn't available.
    """
    try:
        from PIL import ImageFont, ImageDraw, Image
        import arabic_reshaper
        from bidi.algorithm import get_display

        if font_path is None:
            candidates = [
                "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
                "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
            for c in candidates:
                if os.path.exists(c):
                    font_path = c
                    break

        if font_path is None or not os.path.exists(font_path):
            raise FileNotFoundError("Arabic-capable TTF font not found")

        reshaped = arabic_reshaper.reshape(text)
        bidi_text = get_display(reshaped)
        pil_img = Image.fromarray(bgr)
        draw = ImageDraw.Draw(pil_img)
        font = ImageFont.truetype(font_path, font_size)
        # PIL uses RGB; bgr is BGR
        rgb = (color[2], color[1], color[0])
        draw.text(org, bidi_text, font=font, fill=rgb)
        return np.array(pil_img)
    except Exception:
        cv2.putText(bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
        return bgr


def overlay_metrics(
    frame: np.ndarray,
    count: int,
    count_per_oz: float,
    grade_label: str,
    lang: str = 'en',
    font_path: Optional[str] = None,
    sample_weight_g: float = 500.0,
) -> np.ndarray:
    overlay = frame.copy()
    if lang.lower().startswith('fa'):
        y = 40
        overlay = try_draw_farsi(overlay, f"تعداد: {count}", (20, y), (0, 255, 0), font_path); y += 40
        overlay = try_draw_farsi(overlay, f"تعداد در هر اونس: {count_per_oz:.1f}", (20, y), (0, 255, 0), font_path); y += 40
        overlay = try_draw_farsi(overlay, f"انس: {grade_label}", (20, y), (0, 255, 255), font_path); y += 40
        overlay = try_draw_farsi(overlay, f"وزن نمونه: {int(sample_weight_g)} گرم", (20, y), (200, 200, 200), font_path)
    else:
        cv2.putText(overlay, f"Count: {count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Per oz: {count_per_oz:.1f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Ounce grade: {grade_label}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Sample weight: {int(sample_weight_g)} g", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2, cv2.LINE_AA)
    return overlay


def process_image(
    frame_bgr: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, int, float, str]:
    count, annotated, mask, _ = segment_and_count(
        frame_bgr,
        background=args.background,
        min_area=args.min_area,
        max_area=args.max_area,
        min_aspect_ratio=args.min_ar,
        max_aspect_ratio=args.max_ar,
        kernel_size=args.kernel,
    )
    per_oz, label = compute_ounce_grade(count, args.weight)
    with_overlay = overlay_metrics(annotated, count, per_oz, label, lang=args.lang, font_path=args.font, sample_weight_g=args.weight)
    return with_overlay, count, per_oz, label


def run_camera(args: argparse.Namespace) -> None:
    source = 0 if args.source is None else args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera/video source: {source}")

    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    window_name = "Pistachio Ounce (q=quit, w=save)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_save_time = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        output, count, per_oz, label = process_image(frame, args)

        cv2.imshow(window_name, output)
        if args.debug:
            # Show binary mask for debugging
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mask = threshold_image(gray, background=args.background, kernel_size=args.kernel)
            cv2.imshow("mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('w'):
            now = time.time()
            if now - last_save_time > 0.5:
                out_path = f"pistachio_{int(now)}.jpg"
                cv2.imwrite(out_path, output)
                print(f"Saved {out_path}")
                last_save_time = now

    cap.release()
    cv2.destroyAllWindows()


def run_image(args: argparse.Namespace) -> None:
    if not os.path.exists(args.source):
        raise FileNotFoundError(args.source)
    img = cv2.imread(args.source)
    if img is None:
        raise RuntimeError(f"Failed to read image: {args.source}")
    output, count, per_oz, label = process_image(img, args)
    print(f"Count: {count} | Per oz: {per_oz:.1f} | Grade: {label}")
    if args.output:
        cv2.imwrite(args.output, output)
        print(f"Saved: {args.output}")
    else:
        cv2.imshow("Result (press any key)", output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Count pistachios from camera/image and compute ounce grade from a 0.5 kg sample.")
    p.add_argument('--mode', choices=['camera', 'image', 'video'], default='camera', help='Input mode')
    p.add_argument('--source', type=str, default=None, help='Camera index (e.g., 0) or path to image/video file')
    p.add_argument('--weight', type=float, default=500.0, help='Sample weight in grams (default 500g)')
    p.add_argument('--background', choices=['dark', 'light'], default='dark', help='Background tone behind nuts')
    p.add_argument('--min-area', type=float, default=300.0, help='Min contour area to consider as a nut')
    p.add_argument('--max-area', type=float, default=50000.0, help='Max contour area to consider as a nut')
    p.add_argument('--min-ar', type=float, default=1.2, help='Min aspect ratio (long/short side)')
    p.add_argument('--max-ar', type=float, default=5.0, help='Max aspect ratio (long/short side)')
    p.add_argument('--kernel', type=int, default=5, help='Gaussian/morphology kernel size (odd)')
    p.add_argument('--lang', choices=['en', 'fa'], default='en', help='Overlay language')
    p.add_argument('--font', type=str, default=None, help='Path to a TTF font that supports Arabic')
    p.add_argument('--width', type=int, default=None, help='Force camera width')
    p.add_argument('--height', type=int, default=None, help='Force camera height')
    p.add_argument('--debug', action='store_true', help='Show debug mask window')
    p.add_argument('--output', type=str, default=None, help='Output image path when mode=image')
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.mode == 'camera':
        run_camera(args)
    elif args.mode == 'video':
        # Treat video file similar to camera
        run_camera(args)
    else:
        if args.source is None:
            raise SystemExit("--source IMAGE_PATH is required when --mode image")
        run_image(args)


if __name__ == '__main__':
    main()
