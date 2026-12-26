"""Plate crop preprocessing: perspective/tilt deskew, contrast enhancement, denoise, 2-line split."""
from __future__ import annotations

import cv2
import numpy as np


def deskew_plate(bgr: np.ndarray, max_angle: float = 22.0) -> np.ndarray:
    """
    Straighten tilted license plates when estimated tilt exceeds ~3 degrees.
    Uses edge-contour minimum-area rectangle; returns original crop if angle is small or uncertain.
    """
    if bgr is None or bgr.size == 0 or min(bgr.shape[:2]) < 16:
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bgr
    pts = np.vstack(cnts)
    if len(pts) < 10:
        return bgr
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), angle = rect
    if rw < 10 or rh < 6:
        return bgr
    # Normalize angle relative to horizontal plate axis
    if rw < rh:
        angle = angle + 90.0
    if angle > 45.0:
        angle -= 90.0
    if angle < -45.0:
        angle += 90.0
    if abs(angle) < 3.0 or abs(angle) > max_angle:
        return bgr
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def enhance_plate(bgr: np.ndarray, target_h: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """
    Produce two high-quality variants for OCR:
      1. deskewed + Lanczos resized color crop
      2. CLAHE + light bilateral denoise + unsharp mask variant
    """
    deskewed = deskew_plate(bgr)
    h, w = deskewed.shape[:2]
    scale = max(1.0, target_h / max(h, 1))
    if scale > 1.0:
        resized = cv2.resize(deskewed, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LANCZOS4)
    else:
        resized = deskewed.copy()

    # Luminance-channel CLAHE + gentle sharpening
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    enhanced = cv2.bilateralFilter(enhanced, d=3, sigmaColor=25, sigmaSpace=25)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    enhanced = cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)
    return resized, enhanced


def split_two_line_plate(bgr: np.ndarray) -> list[np.ndarray]:
    """
    Detect if a crop is a two-line plate (aspect ratio < 2.4) and split into [top, bottom]
    using horizontal edge projection; otherwise return [bgr].
    """
    h, w = bgr.shape[:2]
    if h == 0 or w / h >= 2.4 or h < 32:
        return [bgr]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Sobel vertical edges highlight characters; row with minimum activity in middle band is the split line
    grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    proj = grad.mean(axis=1)
    lo, hi = int(h * 0.35), int(h * 0.65)
    if hi <= lo:
        return [bgr]
    split_y = lo + int(np.argmin(proj[lo:hi]))
    top = bgr[:split_y, :]
    bot = bgr[split_y:, :]
    if top.shape[0] < 10 or bot.shape[0] < 10:
        return [bgr]
    return [top, bot]
