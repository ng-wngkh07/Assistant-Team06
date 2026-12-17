"""Deterministic bounded small-angle scan deskew and mild contrast preparation."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_ANGLE_DEG = 6.0
MIN_ANGLE_DEG = 0.5
COARSE_STEP_DEG = 0.5
FINE_STEP_DEG = 0.1
THUMB_MAX_DIM = 600
MIN_DIM = 64

MIN_GAIN_OVER_ZERO = 1.08
MIN_GAIN_OVER_MEDIAN = 1.15
MIN_FAR_PEAK_RATIO = 1.04
FAR_PEAK_DEG = 2.0

MIN_CONTRAST_SPAN = 15.0
LOW_CONTRAST_SPAN_THRESHOLD = 165.0
MAX_CONTRAST_GAIN = 2.0
MIN_CONTRAST_GAIN = 1.15


def _normalize_image(image: Image.Image) -> Image.Image:
    """Normalize image mode onto opaque white background when alpha/transparency exists."""
    mode = image.mode
    if mode in ("RGBA", "LA") or (mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba)
        return composited.convert("L" if mode == "LA" else "RGB")
    if mode == "1":
        return image.convert("L")
    if mode in ("L", "RGB"):
        return image.copy()
    return image.convert("RGB")


def _projection_score(ink_img: Image.Image, angle_deg: float, win: int) -> float:
    """Compute high-pass horizontal ink projection energy at a candidate rotation angle."""
    rot = ink_img.rotate(
        angle_deg,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=0,
    )
    proj = np.asarray(rot, dtype=np.float64).sum(axis=1)
    # 3-tap smoothing removes resampling-grid bias between 0.0° and small non-zero angles.
    smooth = np.convolve(proj, np.array([0.25, 0.5, 0.25], dtype=np.float64), mode="same")
    local_mean = np.convolve(smooth, np.ones(win, dtype=np.float64) / float(win), mode="same")
    hp = smooth - local_mean
    return float(np.dot(hp, hp))


def _estimate_skew(gray: np.ndarray) -> tuple[float, float]:
    """Estimate bounded deskew angle in [-6.0, 6.0] degrees and gain ratio over 0°."""
    h, w = gray.shape
    if max(h, w) > THUMB_MAX_DIM:
        scale = THUMB_MAX_DIM / float(max(h, w))
        tw = max(1, int(round(w * scale)))
        th = max(1, int(round(h * scale)))
        thumb_img = Image.fromarray(gray, mode="L").resize(
            (tw, th),
            resample=Image.Resampling.BILINEAR,
        )
        arr = np.asarray(thumb_img, dtype=np.float32)
    else:
        th, tw = h, w
        arr = gray.astype(np.float32)

    bg = float(np.percentile(arr, 85))
    dark = float(np.percentile(arr, 0.5))  # Sparse tables may cover less than 2% of the page.
    spread = bg - dark
    if spread < 12.0 or bg < 100.0 or float(np.percentile(arr, 50)) < bg - 0.45 * spread:
        return 0.0, 1.0

    thresh = bg - max(12.0, 0.35 * spread)
    ink_mask = arr < thresh
    ink_count = int(ink_mask.sum())
    ink_ratio = ink_count / float(th * tw)
    if ink_ratio < 0.003 or ink_ratio > 0.60 or ink_count < 200:
        return 0.0, 1.0

    ys, xs = np.nonzero(ink_mask)
    span_y = int(ys.max() - ys.min()) + 1
    span_x = int(xs.max() - xs.min()) + 1
    if span_y < max(20, int(0.08 * th)) or span_x < max(40, int(0.15 * tw)):
        return 0.0, 1.0

    max_rad = math.radians(MAX_ANGLE_DEG)
    pad_x = int(math.ceil(0.5 * th * math.sin(max_rad))) + 4
    pad_y = int(math.ceil(0.5 * tw * math.sin(max_rad))) + 4
    padded = np.pad(
        ink_mask.astype(np.uint8) * 255,
        ((pad_y, pad_y), (pad_x, pad_x)),
        mode="constant",
        constant_values=0,
    )
    ink_img = Image.fromarray(padded, mode="L")

    win = max(15, min(41, (th // 15) | 1))

    coarse_angles = [round(-MAX_ANGLE_DEG + COARSE_STEP_DEG * i, 2) for i in range(25)]
    coarse_scores: list[tuple[float, float]] = [
        (ang, _projection_score(ink_img, ang, win)) for ang in coarse_angles
    ]
    zero_score = next(s for a, s in coarse_scores if a == 0.0)
    if zero_score <= 0.0:
        return 0.0, 1.0

    coarse_median = float(np.median([s for _, s in coarse_scores]))
    best_coarse_angle, _ = max(coarse_scores, key=lambda item: (item[1], -abs(item[0])))

    fine_candidates: list[float] = []
    for i in range(-5, 6):
        ang = round(best_coarse_angle + FINE_STEP_DEG * i, 2)
        if -MAX_ANGLE_DEG <= ang <= MAX_ANGLE_DEG:
            fine_candidates.append(ang)

    best_angle = best_coarse_angle
    best_score = -1.0
    for ang in fine_candidates:
        score = _projection_score(ink_img, ang, win)
        if score > best_score or (score == best_score and abs(ang) < abs(best_angle)):
            best_score = score
            best_angle = ang

    if abs(best_angle) < MIN_ANGLE_DEG:
        return 0.0, 1.0

    gain_over_zero = best_score / zero_score
    if gain_over_zero < MIN_GAIN_OVER_ZERO:
        return 0.0, 1.0
    if coarse_median <= 0.0 or (best_score / coarse_median) < MIN_GAIN_OVER_MEDIAN:
        return 0.0, 1.0

    far = [s for a, s in coarse_scores if abs(a - best_angle) >= FAR_PEAK_DEG]
    if far and best_score < max(far) * MIN_FAR_PEAK_RATIO:
        return 0.0, 1.0

    # A steep scan can produce misleading secondary peaks inside the correction range.
    for outside in range(8, 25, 2):
        for sign in (-1, 1):
            if _projection_score(ink_img, sign * outside, win) >= best_score:
                return 0.0, 1.0
    return round(float(best_angle), 2), float(gain_over_zero)


def _interior_slice(arr: np.ndarray) -> np.ndarray:
    """Crop a 2% margin on each side to ignore thin scanner borders when measuring contrast."""
    h, w = arr.shape[:2]
    if min(h, w) < MIN_DIM:
        return arr
    my = max(1, int(round(0.02 * h)))
    mx = max(1, int(round(0.02 * w)))
    return arr[my : h - my, mx : w - mx]


def _maybe_enhance_contrast(
    work_img: Image.Image,
    gray: np.ndarray,
) -> tuple[Image.Image, dict[str, float] | None]:
    """Apply bounded linear contrast stretch on faded low-contrast scans without clipping ink."""
    inner = _interior_slice(gray)
    low = float(np.percentile(inner, 0.5))
    high = float(np.percentile(inner, 98.0))
    span = high - low
    if np.median(inner) < high - 0.35 * span:
        return work_img, None

    if span < MIN_CONTRAST_SPAN or span >= LOW_CONTRAST_SPAN_THRESHOLD or high < 90.0:
        return work_img, None

    dst_high = min(245.0, high + 0.65 * max(0.0, 245.0 - high))
    max_gain_no_crush = (dst_high - 15.0) / max(span, 1.0)
    gain = min(MAX_CONTRAST_GAIN, max_gain_no_crush, 210.0 / max(span, 1.0))
    if gain < MIN_CONTRAST_GAIN:
        return work_img, None

    arr = np.asarray(work_img, dtype=np.float32)
    stretched = np.clip(np.rint(dst_high + gain * (arr - high)), 0.0, 255.0).astype(np.uint8)
    enhanced_img = Image.fromarray(stretched, mode=work_img.mode)

    gray_after = (
        stretched
        if work_img.mode == "L"
        else np.asarray(enhanced_img.convert("L"), dtype=np.uint8)
    )
    inner_after = _interior_slice(gray_after)
    span_after = float(np.percentile(inner_after, 98.0)) - float(np.percentile(inner_after, 0.5))

    return enhanced_img, {
        "contrast_gain": round(float(gain), 4),
        "contrast_span_before": round(float(span), 2),
        "contrast_span_after": round(float(span_after), 2),
    }


def _estimate_bg_fill(work_img: Image.Image) -> int | tuple[int, int, int]:
    """Estimate light paper fill color from the 90th percentile of pixel intensities."""
    arr = np.asarray(work_img, dtype=np.uint8)
    if work_img.mode == "L":
        p90 = int(round(float(np.percentile(arr, 90))))
        return min(255, max(180, p90)) if p90 >= 140 else p90
    channels = []
    for c in range(3):
        p90 = int(round(float(np.percentile(arr[..., c], 90))))
        channels.append(min(255, max(180, p90)) if p90 >= 140 else p90)
    return (channels[0], channels[1], channels[2])


def prepare_scan(png: bytes) -> tuple[bytes, dict[str, Any]]:
    """Deterministically deskew small angles (+/-6°) and mildly improve low-contrast scans.

    Returns ``(png, {})`` unchanged on straight normal-contrast pages, weak evidence,
    or invalid/unsupported inputs.
    """
    try:
        if not isinstance(png, bytes) or not png.startswith(PNG_SIGNATURE):
            return png, {}

        with Image.open(io.BytesIO(png)) as image:
            if image.width * image.height > 16000000:
                return png, {}
            image.load()
            orig_w, orig_h = image.size
            if orig_w < MIN_DIM or orig_h < MIN_DIM:
                return png, {}
            work_img = _normalize_image(image)

        gray = np.asarray(work_img.convert("L"), dtype=np.uint8)
        angle_deg, gain_ratio = _estimate_skew(gray)
        deskew_applied = abs(angle_deg) >= MIN_ANGLE_DEG

        work_img, contrast_meta = _maybe_enhance_contrast(work_img, gray)
        contrast_applied = contrast_meta is not None

        if not deskew_applied and not contrast_applied:
            return png, {}

        if deskew_applied:
            bg_fill = _estimate_bg_fill(work_img)
            work_img = work_img.rotate(
                angle_deg,
                resample=Image.Resampling.BICUBIC,
                expand=True,
                fillcolor=bg_fill,
            )

        buf = io.BytesIO()
        work_img.save(buf, format="PNG", optimize=False)
        out_w, out_h = work_img.size

        meta: dict[str, Any] = {
            "deskewed": bool(deskew_applied),
            "angle_deg": round(float(angle_deg), 2) if deskew_applied else 0.0,
            "contrast_enhanced": bool(contrast_applied),
            "original_size": [int(orig_w), int(orig_h)],
            "output_size": [int(out_w), int(out_h)],
        }
        if deskew_applied:
            meta["skew_gain_ratio"] = round(float(gain_ratio), 4)
            meta["expanded"] = True
        if contrast_meta is not None:
            meta.update(contrast_meta)

        return buf.getvalue(), meta
    except Exception:
        return png, {}
