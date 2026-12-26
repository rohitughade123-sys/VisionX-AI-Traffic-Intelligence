"""Batched plate detection, vehicle-to-plate association, and full video plate scan pipeline."""
from __future__ import annotations

import gc
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from db import DATA, clear_video_plates, q, q_insert, rebuild_tracks_for_video, set_job
from .consensus import build_consensus
from .ocr import HybridOCREngine
from .quality import score_plate_crop, select_diverse_candidates

VEH_PLATE = ("car", "motorcycle", "bus", "truck")


def plate_weights() -> str:
    p = os.environ.get("PLATE_WEIGHTS")
    if p:
        if not Path(p).exists():
            raise FileNotFoundError(f"PLATE_WEIGHTS file not found: {p}")
        return p
    f = DATA / "models" / os.environ.get("PLATE_FILE", "license-plate-finetune-v1n.pt")
    if not f.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=os.environ.get("PLATE_REPO", "morsetechlab/yolov11-license-plate-detection"),
            filename=f.name,
            local_dir=str(DATA / "models"),
        )
    return str(f)


def _jpeg_bytes(img: np.ndarray, maxw: int = 960, quality: int = 88) -> bytes:
    if img.shape[1] > maxw:
        scale = maxw / img.shape[1]
        img = cv2.resize(img, (maxw, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def is_plausible_plate_in_vehicle(
    pbox: tuple[float, float, float, float],
    vbox: tuple[float, float, float, float],
) -> tuple[bool, float]:
    """
    Validate spatial containment and vehicle-relative geometry.
    Returns (is_valid, association_score).
    """
    px1, py1, px2, py2 = pbox
    vx1, vy1, vx2, vy2 = vbox
    pw, ph = px2 - px1, py2 - py1
    vw, vh = vx2 - vx1, vy2 - vy1
    if pw <= 4 or ph <= 3 or vw <= 10 or vh <= 10:
        return False, 0.0

    # Containment ratio (area of plate inside vehicle / total plate area)
    ix1, iy1 = max(px1, vx1), max(py1, vy1)
    ix2, iy2 = min(px2, vx2), min(py2, vy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    containment = inter / max(pw * ph, 1e-6)
    if containment < 0.85:
        return False, 0.0

    # Relative size bounds (prevents grabbing huge billboards or tiny noise)
    if pw / vw > 0.72 or ph / vh > 0.45:
        return False, 0.0

    # Plate center relative to vehicle box: plates sit on the lower bumper half (avoids truck/bus roof & windshield banners)
    pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
    rel_x = (pcx - vx1) / vw
    rel_y = (pcy - vy1) / vh
    if rel_y < 0.45 or rel_x < 0.08 or rel_x > 0.92:
        return False, 0.0

    # Aspect ratio sanity (wide single-line or compact two-line)
    ar = pw / ph
    if ar < 1.0 or ar > 7.5:
        return False, 0.0

    # Score prefers centered-bottom plates
    center_pref = 1.0 - abs(rel_x - 0.5) * 1.4
    lower_pref = min(1.0, rel_y)
    return True, containment * 0.5 + max(0.0, center_pref) * 0.25 + lower_pref * 0.25


def assign_plates_to_vehicles(
    plate_dets: list[dict[str, Any]],
    vehicles: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """
    Resolve many-to-many overlaps in a single frame so a plate is never assigned
    to a neighboring/background vehicle. Each plate box can belong to at most one vehicle.
    """
    assigned: dict[int, dict[str, Any]] = {}
    used_plates: set[int] = set()

    # Sort vehicles foreground-first (larger y2 = closer to camera, then smaller area for specificity)
    vehs_sorted = sorted(
        vehicles,
        key=lambda v: (-v["y2"], (v["x2"] - v["x1"]) * (v["y2"] - v["y1"])),
    )

    for v in vehs_sorted:
        vbox = (v["x1"], v["y1"], v["x2"], v["y2"])
        best_idx = None
        best_score = -1.0
        for idx, pd in enumerate(plate_dets):
            if idx in used_plates:
                continue
            ok, geo_score = is_plausible_plate_in_vehicle(pd["abox"], vbox)
            if not ok:
                continue
            sc = geo_score * 0.6 + pd["det_conf"] * 0.4
            if sc > best_score:
                best_score = sc
                best_idx = idx
        if best_idx is not None:
            used_plates.add(best_idx)
            assigned[v["tid"]] = plate_dets[best_idx]
    return assigned


def _sample_vehicle_frames(vid: str, fps: float, max_samples_per_track: int = 28) -> tuple[dict[int, list[dict]], dict[int, str]]:
    """
    Select well-distributed candidate frames across each vehicle track (not just the single largest box),
    combining even temporal sampling with top-size frames so we catch the sharpest front/rear angles.
    """
    # Ensure tracks table is populated
    if not q("SELECT 1 FROM tracks WHERE vid=? LIMIT 1", (vid,)):
        rebuild_tracks_for_video(vid)

    vq = ",".join(f"'{c}'" for c in VEH_PLATE)
    track_rows = q(f"SELECT tid, cls FROM tracks WHERE vid=? AND cls IN ({vq})", (vid,))
    tid_cls = {r["tid"]: r["cls"] for r in track_rows}
    want: dict[int, list[dict]] = defaultdict(list)

    for tid in tid_cls:
        dets = q(
            "SELECT frame, t, x1, y1, x2, y2, conf FROM dets "
            "WHERE vid=? AND tid=? AND (x2-x1)>=45 ORDER BY frame",
            (vid, tid),
        )
        if not dets:
            continue
        # Temporal sampling across the whole track
        step = max(1, len(dets) // max_samples_per_track)
        picked_map: dict[int, dict] = {d["frame"]: d for d in dets[::step]}
        # Also include top 6 largest-area frames in case peak closeness fell between steps
        by_area = sorted(dets, key=lambda d: (d["x2"] - d["x1"]) * (d["y2"] - d["y1"]), reverse=True)
        for d in by_area[:6]:
            picked_map[d["frame"]] = d
        for f, d in picked_map.items():
            want[f].append({"tid": tid, **d})

    return want, tid_cls


def run_plate_scan(
    vid: str,
    job_lock,
    preferred_region: str | None = None,
    use_paddle_fallback: bool = True,
):
    """Execute upgraded multi-frame plate detection, quality selection, OCR, and consensus."""
    pm = ocr = None
    with job_lock:
        try:
            import torch
            from ultralytics import YOLO

            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            v_rows = q("SELECT * FROM videos WHERE id=?", (vid,))
            if not v_rows:
                raise ValueError(f"Video {vid} not found")
            v = v_rows[0]
            fps = float(v["fps"] or 30.0)
            fw, fh = int(v["width"]), int(v["height"])

            want, tid_cls = _sample_vehicle_frames(vid, fps)
            total_vehicles = len(tid_cls)
            set_job(
                vid,
                "plates",
                "running",
                0.02,
                meta={"vehicles": total_vehicles, "found": 0, "readable": 0, "stage": "Loading models"},
            )

            pm = YOLO(plate_weights())
            ocr = HybridOCREngine(use_paddle_fallback=use_paddle_fallback)
            clear_video_plates(vid)

            # Stage 1: Sequential video pass to detect plates in vehicle crops & score quality
            last_frame = max(want) if want else -1
            candidates_by_tid: dict[int, list[dict[str, Any]]] = defaultdict(list)

            cap = cv2.VideoCapture(v["path"])
            frame_idx = 0
            while frame_idx <= last_frame and cap.grab():
                if frame_idx in want:
                    ok, fr = cap.retrieve()
                    if ok and fr is not None:
                        vehs = want[frame_idx]
                        # Batch-crop vehicles in this frame for fast GPU plate detection
                        crops, offsets = [], []
                        for veh in vehs:
                            vx1 = max(0, int(veh["x1"]))
                            vy1 = max(0, int(veh["y1"]))
                            vx2 = min(fw, int(veh["x2"]))
                            vy2 = min(fh, int(veh["y2"]))
                            vc = fr[vy1:vy2, vx1:vx2]
                            if vc.size > 0 and vc.shape[0] >= 20 and vc.shape[1] >= 20:
                                crops.append(vc)
                                offsets.append((vx1, vy1, veh))

                        if crops:
                            preds = pm.predict(
                                crops,
                                imgsz=640,
                                conf=0.28,
                                device=dev,
                                verbose=False,
                            )
                            frame_plate_dets: list[dict[str, Any]] = []
                            for res_p, (ox, oy, _veh) in zip(preds, offsets):
                                if res_p.boxes is None or len(res_p.boxes) == 0:
                                    continue
                                for (px1, py1, px2, py2), pconf in zip(
                                    res_p.boxes.xyxy.tolist(),
                                    res_p.boxes.conf.tolist(),
                                ):
                                    ax1, ay1, ax2, ay2 = px1 + ox, py1 + oy, px2 + ox, py2 + oy
                                    frame_plate_dets.append({
                                        "abox": (ax1, ay1, ax2, ay2),
                                        "det_conf": float(pconf),
                                    })

                            if frame_plate_dets:
                                matched = assign_plates_to_vehicles(frame_plate_dets, vehs)
                                for tid, pd in matched.items():
                                    ax1, ay1, ax2, ay2 = pd["abox"]
                                    bw, bh = ax2 - ax1, ay2 - ay1
                                    pad_x, pad_y = bw * 0.12, bh * 0.16
                                    cx1 = max(0, int(ax1 - pad_x))
                                    cy1 = max(0, int(ay1 - pad_y))
                                    cx2 = min(fw, int(ax2 + pad_x))
                                    cy2 = min(fh, int(ay2 + pad_y))
                                    raw_crop = fr[cy1:cy2, cx1:cx2]
                                    if raw_crop.size == 0:
                                        continue
                                    qinfo = score_plate_crop(raw_crop, pd["det_conf"], bw, bh, pd["abox"], fw, fh)
                                    veh_box = next(x for x in vehs if x["tid"] == tid)
                                    candidates_by_tid[tid].append({
                                        "tid": tid,
                                        "frame": frame_idx,
                                        "t": float(veh_box["t"]),
                                        "vbox": (veh_box["x1"], veh_box["y1"], veh_box["x2"], veh_box["y2"]),
                                        "abox": pd["abox"],
                                        "box_w": bw,
                                        "box_h": bh,
                                        "det_conf": pd["det_conf"],
                                        "quality": qinfo["quality"],
                                        "raw_crop": raw_crop.copy(),
                                        "frame_jpeg": None,  # Deferred to keep RAM low on 8GB laptop
                                    })
                frame_idx += 1
                if frame_idx % 15 == 0 or frame_idx > last_frame:
                    prog = 0.05 + 0.55 * (frame_idx / max(1, last_frame + 1))
                    set_job(
                        vid,
                        "plates",
                        "running",
                        prog,
                        meta={
                            "vehicles": total_vehicles,
                            "found": len(candidates_by_tid),
                            "readable": 0,
                            "stage": "Detecting plates",
                        },
                    )
            cap.release()

            # Stage 2: Select top diverse frames per track, run OCR, and compute consensus
            best_frames_needed: dict[int, list[tuple[int, int, tuple, tuple]]] = defaultdict(list)
            found_count = len(candidates_by_tid)
            readable_count = 0
            tids_with_plates = list(candidates_by_tid.keys())

            for idx_t, tid in enumerate(tids_with_plates):
                picked = select_diverse_candidates(candidates_by_tid[tid], fps=fps, max_k=12, min_gap_sec=0.2)
                reads_for_consensus: list[dict[str, Any]] = []

                for cand in picked:
                    raw_crop = cand["raw_crop"]
                    # Enlarged display crop (preserve raw crop separately)
                    s = max(1.0, 96.0 / max(raw_crop.shape[0], 1))
                    disp_crop = (
                        cv2.resize(raw_crop, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
                        if s > 1.0
                        else raw_crop
                    )

                    if cand["box_w"] < 24:
                        ocr_res = None
                        raw_t, norm_t, cprobs, oconf, eng, reg_p, reg_prob = "", "", [], 0.0, "none", None, 0.0
                        readable_flag = 0
                        reason = "Plate too small (<24px wide) to read reliably"
                    else:
                        ocr_res = ocr.read(raw_crop)
                        raw_t = ocr_res.raw_text
                        norm_t = ocr_res.norm_text
                        cprobs = ocr_res.char_probs
                        oconf = ocr_res.confidence
                        eng = ocr_res.engine
                        reg_p = ocr_res.region
                        reg_prob = ocr_res.region_prob
                        readable_flag = 1 if (len(norm_t) >= 4 and oconf >= 0.45) else 0
                        reason = "" if readable_flag else "Low OCR confidence on this frame"

                    read_id = q_insert(
                        "INSERT INTO plate_reads("
                        "vid, tid, frame, t, px1, py1, px2, py2, det_conf, quality, "
                        "raw_text, norm_text, char_probs, ocr_conf, ocr_engine, "
                        "region_pred, region_prob, readable, reason"
                        ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            vid,
                            tid,
                            cand["frame"],
                            cand["t"],
                            *cand["abox"],
                            cand["det_conf"],
                            cand["quality"],
                            raw_t,
                            norm_t,
                            json.dumps(cprobs),
                            oconf,
                            eng,
                            reg_p,
                            reg_prob,
                            readable_flag,
                            reason,
                        ),
                    )
                    key = f"{vid}_{tid}_{cand['frame']}"
                    cv2.imwrite(str(DATA / "plates" / f"{key}_raw.jpg"), raw_crop)
                    cv2.imwrite(str(DATA / "plates" / f"{key}_crop.jpg"), disp_crop)

                    reads_for_consensus.append({
                        "id": read_id,
                        "frame": cand["frame"],
                        "t": cand["t"],
                        "det_conf": cand["det_conf"],
                        "quality": cand["quality"],
                        "norm_text": norm_t,
                        "char_probs": cprobs,
                        "ocr_conf": oconf,
                        "region_pred": reg_p,
                        "region_prob": reg_prob,
                        "box_w": cand["box_w"],
                        "vbox": cand["vbox"],
                        "abox": cand["abox"],
                    })

                cons = build_consensus(reads_for_consensus, preferred_region=preferred_region)
                if cons.status in ("confirmed", "probable"):
                    readable_count += 1

                q(
                    "INSERT INTO plate_results("
                    "vid, tid, cls, plate_text, raw_best, region_code, region_label, "
                    "region_conf, det_conf, ocr_conf, agreement, frames_used, frames_detected, "
                    "status, reason, corrections, best_read_id, best_frame, best_t"
                    ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        vid,
                        tid,
                        tid_cls.get(tid, "car"),
                        cons.plate_text,
                        cons.raw_best,
                        cons.region_code,
                        cons.region_label,
                        cons.region_conf,
                        cons.det_conf,
                        cons.ocr_conf,
                        cons.agreement,
                        cons.frames_used,
                        cons.frames_detected,
                        cons.status,
                        cons.reason,
                        json.dumps(cons.corrections),
                        cons.best_read_id,
                        cons.best_frame,
                        cons.best_t,
                    ),
                )

                # Queue best frame for annotated context image export (sequential read in Stage 3)
                if cons.best_frame is not None:
                    best_item = next((x for x in reads_for_consensus if x["frame"] == cons.best_frame), None)
                    if best_item:
                        best_frames_needed[cons.best_frame].append(
                            (tid, cons.best_frame, best_item["vbox"], best_item["abox"])
                        )

                prog = 0.60 + 0.30 * ((idx_t + 1) / max(1, len(tids_with_plates)))
                set_job(
                    vid,
                    "plates",
                    "running",
                    prog,
                    meta={
                        "vehicles": total_vehicles,
                        "found": found_count,
                        "readable": readable_count,
                        "stage": "Running OCR & consensus",
                    },
                )

            # Stage 3: Single sequential pass to save annotated full-frame images for best plate reads
            if best_frames_needed:
                max_bf = max(best_frames_needed)
                cap = cv2.VideoCapture(v["path"])
                fi = 0
                while fi <= max_bf and cap.grab():
                    if fi in best_frames_needed:
                        ok, fr = cap.retrieve()
                        if ok and fr is not None:
                            for tid, _f, vbox, abox in best_frames_needed[fi]:
                                ann = fr.copy()
                                cv2.rectangle(
                                    ann,
                                    (int(vbox[0]), int(vbox[1])),
                                    (int(vbox[2]), int(vbox[3])),
                                    (80, 220, 120),
                                    3,
                                )
                                cv2.rectangle(
                                    ann,
                                    (int(abox[0]), int(abox[1])),
                                    (int(abox[2]), int(abox[3])),
                                    (0, 220, 255),
                                    3,
                                )
                                key = f"{vid}_{tid}_{fi}"
                                (DATA / "plates" / f"{key}_frame.jpg").write_bytes(_jpeg_bytes(ann))
                    fi += 1
                cap.release()

            set_job(
                vid,
                "plates",
                "done",
                1.0,
                meta={
                    "vehicles": total_vehicles,
                    "found": found_count,
                    "readable": readable_count,
                    "stage": "Complete",
                },
            )
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if isinstance(e, ImportError):
                msg += " — install plate dependencies (fast-plate-ocr / onnxruntime)."
            set_job(vid, "plates", "failed", 0.0, error=msg)
        finally:
            del pm, ocr
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
