"""Plate-specific OCR engines: fast-plate-ocr (primary) + PaddleOCR recognition-only (fallback)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# Must be set before Paddle/PaddleX is ever imported to avoid Windows oneDNN crash
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np

from .preprocess import enhance_plate, split_two_line_plate
from .regions import clean_plate_text


@dataclass
class OCRRead:
    raw_text: str
    norm_text: str
    char_probs: list[float] = field(default_factory=list)
    confidence: float = 0.0
    region: str | None = None
    region_prob: float = 0.0
    engine: str = "fast-plate-ocr"


class FastPlateOCREngine:
    """Lightweight ONNX plate recognizer (65+ countries, per-char probabilities + region head)."""

    def __init__(self, model_name: str | None = None):
        from fast_plate_ocr import LicensePlateRecognizer

        self.model_name = model_name or os.environ.get("FAST_PLATE_OCR_MODEL", "cct-s-v2-global-model")
        self.rec = LicensePlateRecognizer(self.model_name, device="cpu")

    def _infer_one(self, bgr: np.ndarray) -> OCRRead:
        # fast-plate-ocr expects BGR/RGB numpy array; convert BGR -> RGB for CCT models
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        preds = self.rec.run(rgb, return_confidence=True, remove_pad_char=True)
        if not preds:
            return OCRRead(raw_text="", norm_text="", engine="fast-plate-ocr")
        p = preds[0]
        raw = (p.plate or "").strip()
        probs: list[float] = []
        if p.char_probs is not None:
            arr = np.asarray(p.char_probs).reshape(-1)
            probs = [float(x) for x in arr[: len(raw)]]
        norm = clean_plate_text(raw)
        # Align char_probs length to norm_text if characters were stripped
        if len(probs) != len(norm):
            # Map kept alphanumeric positions
            kept = [probs[i] for i, ch in enumerate(raw.upper()) if ch.isalnum() and i < len(probs)]
            if len(kept) >= len(norm):
                probs = kept[len(kept) - len(norm) :]
            else:
                probs = kept
        conf = float(np.mean(probs)) if probs else 0.0
        region = p.region if p.region and str(p.region).lower() != "unknown" else None
        region_prob = float(p.region_prob or 0.0) if region else 0.0
        return OCRRead(
            raw_text=raw,
            norm_text=norm,
            char_probs=[round(x, 4) for x in probs],
            confidence=round(conf, 4),
            region=region,
            region_prob=round(region_prob, 4),
            engine="fast-plate-ocr",
        )

    def read(self, crop_bgr: np.ndarray) -> OCRRead:
        resized, enhanced = enhance_plate(crop_bgr, target_h=96)
        r1 = self._infer_one(resized)
        r2 = self._infer_one(enhanced)
        # Prefer the reading with valid length (5-10) and higher confidence
        def _rank(r: OCRRead) -> float:
            len_bonus = 0.15 if 5 <= len(r.norm_text) <= 10 else 0.0
            return r.confidence + len_bonus

        return r1 if _rank(r1) >= _rank(r2) else r2


class PaddleRecEngine:
    """
    PaddleOCR recognition-only fallback (no heavy text detection pass on tiny plate crops).
    Uses TextRecognition when available in PaddleOCR 3.x, with Windows oneDNN disabled.
    """

    def __init__(self):
        self._mode = "rec_only"
        try:
            from paddleocr import TextRecognition

            try:
                self._rec = TextRecognition(enable_mkldnn=False)
            except TypeError:
                self._rec = TextRecognition()
        except Exception:
            self._mode = "full"
            from paddleocr import PaddleOCR

            last = None
            for kw in (
                {
                    "use_doc_orientation_classify": False,
                    "use_doc_unwarping": False,
                    "use_textline_orientation": False,
                    "lang": "en",
                    "enable_mkldnn": False,
                },
                {
                    "use_doc_orientation_classify": False,
                    "use_doc_unwarping": False,
                    "use_textline_orientation": False,
                    "lang": "en",
                },
                {"use_angle_cls": False, "lang": "en", "show_log": False, "enable_mkldnn": False},
            ):
                try:
                    self._rec = PaddleOCR(**kw)
                    last = None
                    break
                except Exception as e:
                    last = e
            if last is not None:
                raise last

    def _infer_line(self, img: np.ndarray) -> tuple[str, float]:
        if self._mode == "rec_only":
            res = self._rec.predict(img)
            for r in res or []:
                if r is None:
                    continue
                if hasattr(r, "get"):
                    return str(r.get("rec_text", "")), float(r.get("rec_score", 0.0))
                if hasattr(r, "res") and isinstance(r.res, dict):
                    return str(r.res.get("rec_text", "")), float(r.res.get("rec_score", 0.0))
            return "", 0.0
        res = self._rec.predict(img) if hasattr(self._rec, "predict") else self._rec.ocr(img, cls=False)
        parts: list[tuple[str, float]] = []
        for r in res or []:
            if r is None:
                continue
            if hasattr(r, "keys"):
                parts += list(zip(r.get("rec_texts", []), r.get("rec_scores", [])))
            else:
                parts += [(ln[1][0], ln[1][1]) for ln in r]
        if not parts:
            return "", 0.0
        txt = "".join(t for t, _ in parts)
        conf = float(sum(c for _, c in parts) / len(parts))
        return txt, conf

    def read(self, crop_bgr: np.ndarray) -> OCRRead:
        resized, enhanced = enhance_plate(crop_bgr, target_h=96)
        best = OCRRead(raw_text="", norm_text="", engine="paddleocr-rec")
        for variant in (resized, enhanced):
            lines = split_two_line_plate(variant)
            texts, scores = [], []
            for ln in lines:
                t, c = self._infer_line(ln)
                if t.strip():
                    texts.append(t.strip())
                    scores.append(c)
            raw = " ".join(texts)
            norm = clean_plate_text(raw)
            conf = float(np.mean(scores)) if scores else 0.0
            cand = OCRRead(
                raw_text=raw,
                norm_text=norm,
                char_probs=[round(conf, 4)] * len(norm),
                confidence=round(conf, 4),
                engine="paddleocr-rec",
            )
            if len(cand.norm_text) >= 4 and cand.confidence > best.confidence:
                best = cand
        return best


class HybridOCREngine:
    """
    Runs fast-plate-ocr as primary engine and optionally invokes PaddleOCR recognition-only
    as a fallback on ambiguous/low-confidence crops.
    """

    def __init__(self, use_paddle_fallback: bool = True):
        self.primary = FastPlateOCREngine()
        self.use_paddle_fallback = use_paddle_fallback
        self._fallback: PaddleRecEngine | None = None
        self._fallback_failed = False

    def _get_fallback(self) -> PaddleRecEngine | None:
        if not self.use_paddle_fallback or self._fallback_failed:
            return None
        if self._fallback is None:
            try:
                self._fallback = PaddleRecEngine()
            except Exception:
                self._fallback_failed = True
                return None
        return self._fallback

    def read(self, crop_bgr: np.ndarray, fallback_thresh: float = 0.62) -> OCRRead:
        r = self.primary.read(crop_bgr)
        if len(r.norm_text) >= 5 and r.confidence >= fallback_thresh:
            return r
        fb = self._get_fallback()
        if fb is None:
            return r
        try:
            r2 = fb.read(crop_bgr)
        except Exception:
            self._fallback_failed = True
            return r
        if len(r2.norm_text) >= 4 and r2.confidence > r.confidence + 0.08:
            return r2
        return r
