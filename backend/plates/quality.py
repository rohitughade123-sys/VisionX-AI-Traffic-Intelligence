"""Plate crop quality scoring and diverse multi-frame selection."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def estimate_sharpness(bgr: np.ndarray) -> float:
    """Variance of Laplacian on grayscale crop (higher = sharper)."""
    if bgr is None or bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    # Resize to standard width so sharpness is comparable across crop sizes
    h, w = gray.shape[:2]
    if w > 0 and h > 0:
        scale = 120.0 / max(w, 1)
        if abs(scale - 1.0) > 0.1:
            gray = cv2.resize(gray, (max(16, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_contrast(bgr: np.ndarray) -> float:
    """Standard deviation of luminance normalized to [0, 1]."""
    if bgr is None or bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return float(min(1.0, np.std(gray) / 64.0))


def aspect_ratio_score(w: float, h: float) -> float:
    """Score closeness to standard single-line (~3.5-5.0) or two-line (~1.4-2.3) plate aspect ratios."""
    if h <= 0 or w <= 0:
        return 0.0
    ar = w / h
    # Single-line ideal ~4.2, two-line ideal ~1.85
    d_single = abs(ar - 4.2) / 2.2
    d_two = abs(ar - 1.85) / 0.85
    best_d = min(d_single, d_two)
    return float(max(0.0, 1.0 - min(1.0, best_d)))


def score_plate_crop(
    crop_bgr: np.ndarray,
    det_conf: float,
    box_w: float,
    box_h: float,
    abox: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> dict[str, float]:
    """
    Compute composite quality score in [0, 1] for a candidate plate crop.
    Combines: plate size, sharpness, detection confidence, aspect ratio, contrast, and edge penalty.
    """
    # Size score (log scale: 25px -> ~0.15, 60px -> ~0.55, 140px+ -> ~1.0)
    size_score = min(1.0, max(0.0, (math.log2(max(box_w, 8.0)) - 3.0) / 4.2))
    sharp_raw = estimate_sharpness(crop_bgr)
    sharp_score = min(1.0, math.log1p(sharp_raw) / 6.2)
    contrast_score = estimate_contrast(crop_bgr)
    ar_score = aspect_ratio_score(box_w, box_h)
    conf_score = float(min(1.0, max(0.0, det_conf)))

    # Penalize plates touching the frame boundary (likely clipped)
    x1, y1, x2, y2 = abox
    margin = 6
    clipped = (x1 <= margin) or (y1 <= margin) or (x2 >= frame_w - margin) or (y2 >= frame_h - margin)
    edge_factor = 0.72 if clipped else 1.0

    composite = edge_factor * (
        0.30 * size_score
        + 0.25 * sharp_score
        + 0.20 * conf_score
        + 0.15 * ar_score
        + 0.10 * contrast_score
    )
    return {
        "quality": round(float(composite), 4),
        "sharpness": round(sharp_raw, 2),
        "size_score": round(size_score, 3),
        "ar_score": round(ar_score, 3),
    }


def select_diverse_candidates(
    candidates: list[dict[str, Any]],
    fps: float,
    max_k: int = 12,
    min_gap_sec: float = 0.2,
) -> list[dict[str, Any]]:
    """
    Pick up to max_k highest-quality candidates with temporal spacing (min_gap_sec)
    and visual diversity (avoiding near-duplicate crops).
    """
    if not candidates:
        return []
    min_gap_frames = max(2, int(round(fps * min_gap_sec)))
    ordered = sorted(candidates, key=lambda c: c["quality"], reverse=True)
    picked: list[dict[str, Any]] = []
    sigs: list[np.ndarray] = []

    def _sig(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return cv2.resize(g, (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)

    for cand in ordered:
        if len(picked) >= max_k:
            break
        if any(abs(cand["frame"] - p["frame"]) < min_gap_frames for p in picked):
            continue
        s = _sig(cand["raw_crop"])
        # Reject near-identical frames (mean abs diff < 4.5 gray levels)
        if any(float(np.mean(np.abs(s - ps))) < 4.5 for ps in sigs):
            continue
        picked.append(cand)
        sigs.append(s)

    # If temporal/diversity filter was too strict for a short track, backfill top remaining
    if len(picked) < min(4, len(ordered)):
        picked_frames = {p["frame"] for p in picked}
        for cand in ordered:
            if len(picked) >= min(4, len(ordered)):
                break
            if cand["frame"] not in picked_frames:
                picked.append(cand)
                picked_frames.add(cand["frame"])

    return picked
