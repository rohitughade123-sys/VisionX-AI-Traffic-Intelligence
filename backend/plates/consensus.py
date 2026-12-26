"""Multi-frame confidence-weighted consensus voting for license plates."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .regions import ValidationResult, validate_plate


@dataclass
class ConsensusResult:
    plate_text: str
    raw_best: str
    region_code: str | None
    region_label: str | None
    region_conf: float
    det_conf: float
    ocr_conf: float
    agreement: float
    frames_used: int
    frames_detected: int
    status: str  # confirmed | probable | uncertain | unreadable | no_plate
    reason: str
    corrections: list[dict[str, Any]] = field(default_factory=list)
    best_read_id: int | None = None
    best_frame: int | None = None
    best_t: float | None = None


def build_consensus(
    reads: list[dict[str, Any]],
    preferred_region: str | None = None,
) -> ConsensusResult:
    """
    Combine OCR readings from multiple frames of the same vehicle track into one authoritative result.
    Each read dict has: id, frame, t, quality, norm_text, char_probs, ocr_conf, region_pred, region_prob, box_w.
    """
    frames_detected = len(reads)
    if frames_detected == 0:
        return ConsensusResult(
            plate_text="",
            raw_best="",
            region_code=None,
            region_label=None,
            region_conf=0.0,
            det_conf=0.0,
            ocr_conf=0.0,
            agreement=0.0,
            frames_used=0,
            frames_detected=0,
            status="no_plate",
            reason="No license plate detected on this vehicle.",
        )

    # Best quality detected frame (fallback for display even if unreadable)
    best_det = max(reads, key=lambda r: (r.get("ocr_conf", 0.0) * 0.6 + r.get("quality", 0.0) * 0.4))

    usable = [
        r for r in reads
        if len(r.get("norm_text") or "") >= 4 and float(r.get("ocr_conf") or 0.0) >= 0.25
    ]
    if not usable:
        small = all((r.get("box_w") or 0) < 36 for r in reads)
        return ConsensusResult(
            plate_text="",
            raw_best="",
            region_code=None,
            region_label=None,
            region_conf=0.0,
            det_conf=round(float(best_det.get("det_conf") or 0.0), 4),
            ocr_conf=float(best_det.get("ocr_conf") or 0.0),
            agreement=0.0,
            frames_used=0,
            frames_detected=frames_detected,
            status="unreadable",
            reason=(
                "Plate is too small in the footage to read reliably."
                if small
                else "Plate detected, but motion blur, angle, or low contrast prevented reliable OCR."
            ),
            best_read_id=best_det.get("id"),
            best_frame=best_det.get("frame"),
            best_t=best_det.get("t"),
        )

    # Pre-validate each individual read so valid-format reads carry stronger weight
    scored_reads: list[tuple[dict[str, Any], ValidationResult, float]] = []
    for r in usable:
        txt = r["norm_text"]
        cprobs = r.get("char_probs") or []
        vr = validate_plate(
            txt,
            char_probs=cprobs,
            region_hint=r.get("region_pred"),
            preferred_region=preferred_region,
        )
        w = max(0.05, float(r.get("quality") or 0.3)) * max(0.1, float(r.get("ocr_conf") or 0.3))
        if vr.valid:
            w *= 1.35
        scored_reads.append((r, vr, w))

    # Choose dominant plate length by total weight
    len_weights: dict[int, float] = defaultdict(float)
    for r, vr, w in scored_reads:
        use_txt = vr.text if vr.valid else r["norm_text"]
        len_weights[len(use_txt)] += w
    target_len = max(len_weights.items(), key=lambda kv: kv[1])[0]

    aligned = [
        (r, vr, w)
        for r, vr, w in scored_reads
        if len(vr.text if vr.valid else r["norm_text"]) == target_len
    ]

    # Per-character confidence-weighted voting
    voted_chars: list[str] = []
    voted_probs: list[float] = []
    pos_agreements: list[float] = []

    for pos in range(target_len):
        char_votes: dict[str, float] = defaultdict(float)
        char_prob_sum: dict[str, float] = defaultdict(float)
        char_w_sum: dict[str, float] = defaultdict(float)
        total_w = 0.0

        for r, vr, w in aligned:
            use_txt = vr.text if vr.valid else r["norm_text"]
            ch = use_txt[pos]
            cprobs = r.get("char_probs") or []
            p = float(cprobs[pos]) if pos < len(cprobs) else float(r.get("ocr_conf") or 0.5)
            cw = w * max(0.1, p)
            char_votes[ch] += cw
            char_prob_sum[ch] += p * w
            char_w_sum[ch] += w
            total_w += cw

        best_ch = max(char_votes.items(), key=lambda kv: kv[1])[0]
        voted_chars.append(best_ch)
        voted_probs.append(char_prob_sum[best_ch] / max(char_w_sum[best_ch], 1e-6))
        pos_agreements.append(char_votes[best_ch] / max(total_w, 1e-6))

    raw_consensus = "".join(voted_chars)
    mean_char_conf = float(sum(voted_probs) / max(len(voted_probs), 1))
    agreement = float(sum(pos_agreements) / max(len(pos_agreements), 1))

    # Aggregate OCR region hints
    reg_votes: dict[str, float] = defaultdict(float)
    reg_probs: dict[str, list[float]] = defaultdict(list)
    for r, _, w in aligned:
        rp = r.get("region_pred")
        rprob = float(r.get("region_prob") or 0.0)
        if rp and rprob >= 0.45:
            reg_votes[rp] += w * rprob
            reg_probs[rp].append(rprob)
    top_ocr_region = max(reg_votes.items(), key=lambda kv: kv[1])[0] if reg_votes else None
    top_ocr_reg_prob = (
        float(sum(reg_probs[top_ocr_region]) / len(reg_probs[top_ocr_region]))
        if top_ocr_region
        else 0.0
    )

    final_val = validate_plate(
        raw_consensus,
        char_probs=voted_probs,
        region_hint=top_ocr_region,
        preferred_region=preferred_region,
    )
    final_text = final_val.text if final_val.valid else raw_consensus

    # Count how many aligned frames match (exact or <=1 char diff) the final text
    agreeing_frames = 0
    for r, vr, _ in aligned:
        cand = vr.text if vr.valid else r["norm_text"]
        diffs = sum(1 for a, b in zip(cand, final_text) if a != b)
        if diffs <= 1:
            agreeing_frames += 1

    # Pick the best individual read matching the consensus for UI thumbnail/frame jump
    matching_reads = [
        (r, w) for r, vr, w in aligned
        if sum(1 for a, b in zip((vr.text if vr.valid else r["norm_text"]), final_text) if a != b) <= 1
    ]
    best_r = max(matching_reads, key=lambda x: x[1])[0] if matching_reads else best_det

    # Determine honest recognition status
    if final_val.valid and (
        (agreeing_frames >= 2 and mean_char_conf >= 0.70 and agreement >= 0.78)
        or (agreeing_frames == 1 and mean_char_conf >= 0.88)
    ):
        status = "confirmed"
        reason = ""
    elif final_val.valid and mean_char_conf >= 0.65:
        status = "probable"
        reason = "Matches regional plate format, but limited multi-frame agreement or moderate OCR confidence."
    elif (
        not final_val.valid
        and 5 <= len(final_text) <= 10
        and any(c.isalpha() for c in final_text)
        and any(c.isdigit() for c in final_text)
        and agreeing_frames >= 2
        and mean_char_conf >= 0.78
        and agreement >= 0.82
    ):
        status = "probable"
        reason = "Consistent multi-frame reading (unverified regional format)."
    elif len(final_text) >= 4 and mean_char_conf >= 0.45:
        status = "uncertain"
        reason = (
            "Low OCR confidence or motion-blurred crop; verify against the original plate crop."
        )
    else:
        status = "unreadable"
        final_text = ""
        reason = "Plate detected, but motion blur or resolution prevented reliable OCR."

    # Only report country/region when confidently identified (never on uncertain/unreadable reads)
    if status in ("confirmed", "probable") and final_val.valid:
        region_code = final_val.region_code
        region_label = final_val.region_label
        region_conf = round(max(mean_char_conf, top_ocr_reg_prob), 3)
    elif status in ("confirmed", "probable") and top_ocr_region and top_ocr_reg_prob >= 0.85:
        region_code = top_ocr_region
        region_label = f"{top_ocr_region} (OCR hint)"
        region_conf = round(top_ocr_reg_prob, 3)
    else:
        region_code = None
        region_label = None
        region_conf = 0.0

    return ConsensusResult(
        plate_text=final_text,
        raw_best=raw_consensus,
        region_code=region_code,
        region_label=region_label,
        region_conf=region_conf,
        det_conf=round(float(best_r.get("det_conf") or 0.0), 4),
        ocr_conf=round(mean_char_conf, 4),
        agreement=round(agreement, 4),
        frames_used=len(aligned),
        frames_detected=frames_detected,
        status=status,
        reason=reason,
        corrections=final_val.corrections if final_val.valid else [],
        best_read_id=best_r.get("id"),
        best_frame=best_r.get("frame"),
        best_t=best_r.get("t"),
    )
