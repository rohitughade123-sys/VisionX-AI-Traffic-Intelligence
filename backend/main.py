"""VISION-X FastAPI backend entry point with session privacy and demo isolation."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

# Set Paddle oneDNN workaround before any submodule could import Paddle
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from analytics import compute_analytics, compute_carried, ensure_tracks, render_heatmap_png
from db import (
    DATA,
    cleanup_orphaned_and_abandoned_files,
    delete_video_completely,
    get_job,
    init_db,
    q,
    set_job,
)
from demos import get_demo_config, is_plates_enabled_for_video, load_demos
from plates.detector import run_plate_scan
from tracking import crop_img, run_analysis

init_db()
cleanup_orphaned_and_abandoned_files()

JOB = threading.Lock()  # Serialize heavy GPU/RAM jobs on 8 GB laptop
DEMO_ONLY = os.environ.get("VISIONX_DEMO_ONLY", "0") == "1"
PUBLIC_UPLOADS = os.environ.get("VISIONX_PUBLIC_UPLOADS", "0") == "1"
SESSION_COOKIE = "visionx_sid"


def _load_session_secret() -> bytes:
    env_sec = os.environ.get("VISIONX_SESSION_SECRET")
    if env_sec:
        return env_sec.encode("utf-8")
    sec_file = DATA / ".session_secret"
    if sec_file.exists():
        return sec_file.read_bytes().strip()
    raw = secrets.token_hex(32).encode("utf-8")
    sec_file.write_bytes(raw)
    return raw


_SESSION_SECRET = _load_session_secret()


def _sign_session(sid: str) -> str:
    sig = hmac.new(_SESSION_SECRET, sid.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{sid}.{sig}"


def _verify_session(cookie_val: str | None) -> str | None:
    if not cookie_val or "." not in cookie_val:
        return None
    sid, sig = cookie_val.rsplit(".", 1)
    expected = hmac.new(_SESSION_SECRET, sid.encode("utf-8"), hashlib.sha256).hexdigest()
    if hmac.compare_digest(sig, expected):
        return sid
    return None


def _get_or_create_session(request: Request) -> tuple[str, bool]:
    existing = _verify_session(request.cookies.get(SESSION_COOKIE))
    if existing:
        return existing, False
    return secrets.token_hex(16), True


def _set_session_cookie(response: Response, sid: str):
    response.set_cookie(
        key=SESSION_COOKIE,
        value=_sign_session(sid),
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 30,
    )


app = FastAPI(
    title="VISION-X",
    description="Traffic Intelligence, Multi-Object Tracking, and Multi-Region Number Plate Recognition API.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _curated_demo_ids() -> set[str]:
    return {d["video_id"] for d in load_demos()}


def _is_curated_demo(v: dict) -> bool:
    return bool(v.get("is_demo")) and v["id"] in _curated_demo_ids()


def _authorize_video(vid: str, request: Request) -> dict:
    """
    Enforce strict access control for every video & plate route:
      - Curated demos (is_demo=1 & in manifest) are publicly readable.
      - In VISIONX_DEMO_ONLY=1 mode, ANY non-demo video returns 404 (never exposed).
      - In VISIONX_PUBLIC_UPLOADS=1 mode, non-demo videos require matching signed session cookie.
      - In local single-user dev mode, non-demo videos are accessible only to their owning session
        (or legacy local rows with NULL owner_session).
    """
    r = q("SELECT * FROM videos WHERE id=?", (vid,))
    if not r:
        raise HTTPException(404, "Video not found")
    v = r[0]
    if _is_curated_demo(v):
        return v
    if DEMO_ONLY:
        raise HTTPException(404, "Video not found")
    sid = _verify_session(request.cookies.get(SESSION_COOKIE))
    owner = v.get("owner_session")
    if PUBLIC_UPLOADS:
        if not sid or owner != sid:
            raise HTTPException(404, "Video not found")
    else:
        if owner is not None and sid is not None and owner != sid:
            raise HTTPException(404, "Video not found")
    return v


def _sanitize_video(v: dict) -> dict:
    out = dict(v)
    out.pop("path", None)
    out.pop("owner_session", None)
    is_demo = _is_curated_demo(v)
    cfg = get_demo_config(v["id"]) if is_demo else None
    out["is_demo"] = is_demo
    out["plates_enabled"] = bool(cfg.get("plates_enabled", False)) if cfg is not None else True
    out["default_speed"] = float(cfg.get("default_speed", 1.0)) if cfg is not None else 1.0
    if cfg is not None:
        out["demo_title"] = cfg.get("title")
        out["demo_subtitle"] = cfg.get("subtitle")
    return out


def _vpath(v: dict) -> tuple[str, bool]:
    """Return (video_path, is_annotated_fallback). Falls back to annotated MP4 in demo-only mode."""
    p = v.get("path")
    if p and Path(p).exists():
        return p, False
    ann = DATA / "annotated" / f"{v['id']}.mp4"
    if ann.exists():
        return str(ann), True
    raise HTTPException(404, "Video file not available on disk")


def _jpeg(img, maxw: int = 960) -> bytes:
    if img.shape[1] > maxw:
        scale = maxw / img.shape[1]
        img = cv2.resize(img, (maxw, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


@app.get("/api/health")
def health():
    return {"ok": True, "demo_only": DEMO_ONLY}


@app.get("/api/system")
def system():
    info = {"demo_only": DEMO_ONLY, "public_uploads": PUBLIC_UPLOADS}
    try:
        import torch

        cuda = torch.cuda.is_available()
        info.update({
            "torch": torch.__version__,
            "cuda": cuda,
            "device": torch.cuda.get_device_name(0) if cuda else "CPU",
        })
    except Exception as e:
        info.update({"cuda": False, "device": "CPU (precomputed demo mode)" if DEMO_ONLY else "CPU", "error": str(e)})
    try:
        import fast_plate_ocr  # noqa: F401

        info["ocr_primary"] = "fast-plate-ocr (cct-s-v2-global)"
    except Exception:
        info["ocr_primary"] = "unavailable"
    return info


@app.get("/api/demos")
def list_demos():
    return load_demos()


@app.post("/api/videos")
async def upload(request: Request, response: Response, file: UploadFile = File(...)):
    if DEMO_ONLY:
        raise HTTPException(403, "Live video upload is disabled in hosted demo mode. Use Try Demo instead.")
    sid, is_new = _get_or_create_session(request)
    if is_new:
        _set_session_cookie(response, sid)

    vid = uuid.uuid4().hex[:8]
    ext = Path(file.filename or "v.mp4").suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(400, "Unsupported video format")
    p = DATA / "videos" / f"{vid}{ext}"
    with open(p, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    cap = cv2.VideoCapture(str(p))
    ok = cap.isOpened()
    fps, n, w, h = cap.get(5) or 0, int(cap.get(7) or 0), int(cap.get(3)), int(cap.get(4))
    cap.release()
    if not ok or n <= 0 or fps <= 0 or w <= 0:
        p.unlink(missing_ok=True)
        raise HTTPException(400, "Could not read this video (corrupted or unsupported codec)")
    q(
        "INSERT INTO videos(id, name, path, fps, width, height, frames, duration, status, progress, error, device, is_demo, owner_session, created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (vid, file.filename, str(p), fps, w, h, n, n / fps, "uploaded", 0, None, None, 0, sid, time.time()),
    )
    return _sanitize_video(q("SELECT * FROM videos WHERE id=?", (vid,))[0])


@app.get("/api/videos")
def list_videos(request: Request, response: Response):
    """
    Returns curated demos + (in non-demo-only mode) only the caller's authorized personal uploads.
    In VISIONX_DEMO_ONLY=1 mode, personal uploads are NEVER returned.
    """
    demo_ids = _curated_demo_ids()
    rows = q("SELECT * FROM videos ORDER BY COALESCE(is_demo, 0) DESC, rowid DESC")
    if DEMO_ONLY:
        return [_sanitize_video(r) for r in rows if bool(r.get("is_demo")) and r["id"] in demo_ids]

    sid, is_new = _get_or_create_session(request)
    if is_new:
        _set_session_cookie(response, sid)

    visible = []
    for r in rows:
        if bool(r.get("is_demo")) and r["id"] in demo_ids:
            visible.append(_sanitize_video(r))
        elif PUBLIC_UPLOADS:
            if r.get("owner_session") == sid:
                visible.append(_sanitize_video(r))
        else:
            if r.get("owner_session") in (None, sid):
                visible.append(_sanitize_video(r))
    return visible


@app.get("/api/videos/{vid}")
def one(vid: str, request: Request):
    return _sanitize_video(_authorize_video(vid, request))


@app.delete("/api/videos/{vid}")
def delete_video(vid: str, request: Request):
    if DEMO_ONLY:
        raise HTTPException(403, "Deletion is disabled in hosted demo mode.")
    v = _authorize_video(vid, request)
    if _is_curated_demo(v):
        raise HTTPException(400, "Cannot delete a curated VisionX demo video.")
    delete_video_completely(vid)
    return {"ok": True}


@app.post("/api/admin/cleanup")
def run_cleanup():
    if DEMO_ONLY:
        raise HTTPException(403, "Cleanup is disabled in hosted demo mode.")
    return cleanup_orphaned_and_abandoned_files()


@app.get("/api/videos/{vid}/file")
def video_file(vid: str, request: Request):
    """Serve authorized video; uses browser-playable H.264 annotated MP4 for .mov or demo-only mode."""
    v = _authorize_video(vid, request)
    src = Path(v["path"]) if v.get("path") else None
    if not DEMO_ONLY and src and src.exists() and src.suffix.lower() in {".mp4", ".webm"}:
        return FileResponse(src, media_type="video/mp4" if src.suffix.lower() == ".mp4" else "video/webm")
    ann = DATA / "annotated" / f"{vid}.mp4"
    if ann.exists():
        return FileResponse(ann, media_type="video/mp4")
    if src and src.exists():
        return FileResponse(src)
    raise HTTPException(404, "Video file not found")


@app.get("/api/videos/{vid}/annotated")
def annotated(vid: str, request: Request):
    _authorize_video(vid, request)
    p = DATA / "annotated" / f"{vid}.mp4"
    if not p.exists():
        raise HTTPException(404, "No annotated video yet")
    return FileResponse(p, media_type="video/mp4", filename=f"visionx_{vid}_annotated.mp4")


@app.post("/api/videos/{vid}/analyze")
def analyze(vid: str, request: Request, imgsz: int = 640, model: str | None = None):
    if DEMO_ONLY:
        raise HTTPException(403, "Live analysis is disabled in hosted demo mode.")
    v = _authorize_video(vid, request)
    if v["status"] == "processing":
        raise HTTPException(409, "Already processing")
    weights = model if model in {"yolo11n.pt", "yolo11s.pt"} else None
    q("UPDATE videos SET status='processing', progress=0, error=NULL WHERE id=?", (vid,))
    set_job(vid, "analyze", "running", 0.0)
    threading.Thread(
        target=run_analysis,
        args=(vid, max(320, min(1280, imgsz)), JOB, weights),
        daemon=True,
    ).start()
    return {"ok": True}


@app.get("/api/videos/{vid}/detections")
def detections(
    vid: str,
    request: Request,
    start_frame: int | None = Query(default=None, ge=0),
    end_frame: int | None = Query(default=None, ge=0),
):
    _authorize_video(vid, request)
    ensure_tracks(vid)
    tid_cls = {r["tid"]: r["cls"] for r in q("SELECT tid, cls FROM tracks WHERE vid=?", (vid,))}

    if start_frame is not None and end_frame is not None:
        rows = q(
            "SELECT frame, tid, cls, conf, x1, y1, x2, y2 FROM dets "
            "WHERE vid=? AND frame BETWEEN ? AND ? ORDER BY frame",
            (vid, start_frame, end_frame),
        )
    else:
        rows = q("SELECT frame, tid, cls, conf, x1, y1, x2, y2 FROM dets WHERE vid=? ORDER BY frame", (vid,))

    fr: dict[int, list] = defaultdict(list)
    for r in rows:
        cls_name = tid_cls.get(r["tid"], r["cls"])
        fr[r["frame"]].append([
            r["tid"],
            cls_name,
            round(r["conf"], 3),
            round(r["x1"]),
            round(r["y1"]),
            round(r["x2"]),
            round(r["y2"]),
        ])
    return {"frames": fr}


@app.get("/api/videos/{vid}/tracks")
def tracks(vid: str, request: Request):
    _authorize_video(vid, request)
    ensure_tracks(vid)
    return q(
        "SELECT tid, cls, first_t, last_t, n, max_conf, avg_conf, max_w, max_h "
        "FROM tracks WHERE vid=? ORDER BY first_t",
        (vid,),
    )


@app.get("/api/videos/{vid}/tracks/{tid}")
def track(vid: str, tid: int, request: Request):
    v = _authorize_video(vid, request)
    ensure_tracks(vid)
    tmeta = q("SELECT cls FROM tracks WHERE vid=? AND tid=?", (vid, tid))
    rows = q("SELECT frame, t, cls, conf, x1, y1, x2, y2 FROM dets WHERE vid=? AND tid=? ORDER BY frame", (vid, tid))
    if not rows:
        raise HTTPException(404, "Track not found")
    segs = []
    for r in rows:
        if segs and r["t"] - segs[-1]["end"] <= 1.0:
            segs[-1]["end"] = r["t"]
            segs[-1]["end_frame"] = r["frame"]
        else:
            segs.append({"start": r["t"], "end": r["t"], "start_frame": r["frame"], "end_frame": r["frame"]})
    step = max(1, len(rows) // 300)
    box = lambda r: [round(r[k]) for k in ("x1", "y1", "x2", "y2")]
    return {
        "tid": tid,
        "cls": tmeta[0]["cls"] if tmeta else rows[0]["cls"],
        "first_t": rows[0]["t"],
        "last_t": rows[-1]["t"],
        "frames": len(rows),
        "visible_seconds": sum(s["end"] - s["start"] + 1.0 / max(v["fps"], 1.0) for s in segs),
        "max_conf": max(r["conf"] for r in rows),
        "avg_conf": sum(r["conf"] for r in rows) / len(rows),
        "first_box": box(rows[0]),
        "last_box": box(rows[-1]),
        "segments": segs,
        "trail": [[(r["x1"] + r["x2"]) / 2.0, r["y2"], r["t"]] for r in rows[::step]],
    }


@app.get("/api/videos/{vid}/tracks/{tid}/crop")
def crop(vid: str, tid: int, request: Request, frame: int | None = None):
    v = _authorize_video(vid, request)
    if frame is None:
        p = DATA / "crops" / f"{vid}_{tid}.jpg"
        if not p.exists():
            raise HTTPException(404, "No crop")
        return FileResponse(p, media_type="image/jpeg")
    r = q("SELECT * FROM dets WHERE vid=? AND tid=? ORDER BY ABS(frame-?) LIMIT 1", (vid, tid, frame))
    if not r:
        raise HTTPException(404, "Track not found")
    r = r[0]
    vp, _ = _vpath(v)
    cap = cv2.VideoCapture(vp)
    cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
    ok, img = cap.read()
    cap.release()
    if not ok or img is None:
        raise HTTPException(404, "Frame unavailable")
    sx = img.shape[1] / max(float(v["width"]), 1.0)
    sy = img.shape[0] / max(float(v["height"]), 1.0)
    cr = crop_img(img, r["x1"] * sx, r["y1"] * sy, r["x2"] * sx, r["y2"] * sy)
    if cr is None:
        raise HTTPException(404, "Frame unavailable")
    return Response(cv2.imencode(".jpg", cr)[1].tobytes(), media_type="image/jpeg")


@app.get("/api/videos/{vid}/tracks/{tid}/frame")
def track_frame(vid: str, tid: int, request: Request, frame: int | None = None):
    v = _authorize_video(vid, request)
    if frame is None:
        r = q("SELECT * FROM dets WHERE vid=? AND tid=? ORDER BY (x2-x1)*(y2-y1)*conf DESC LIMIT 1", (vid, tid))
    else:
        r = q("SELECT * FROM dets WHERE vid=? AND tid=? ORDER BY ABS(frame-?) LIMIT 1", (vid, tid, frame))
    if not r:
        raise HTTPException(404, "Track not found")
    r = r[0]
    vp, is_annotated = _vpath(v)
    cap = cv2.VideoCapture(vp)
    cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
    ok, img = cap.read()
    cap.release()
    if not ok or img is None:
        raise HTTPException(404, "Frame unavailable")
    # Avoid drawing duplicate bounding boxes when reading from already-annotated demo MP4
    if not is_annotated:
        cv2.rectangle(img, (int(r["x1"]), int(r["y1"])), (int(r["x2"]), int(r["y2"])), (248, 189, 56), 3)
    return Response(_jpeg(img), media_type="image/jpeg")


@app.get("/api/videos/{vid}/analytics")
def analytics(
    vid: str,
    request: Request,
    lx1: float | None = None,
    ly1: float | None = None,
    lx2: float | None = None,
    ly2: float | None = None,
):
    v = _authorize_video(vid, request)
    return compute_analytics(vid, v, lx1, ly1, lx2, ly2)


@app.get("/api/videos/{vid}/heatmap.png")
def heatmap(vid: str, request: Request):
    v = _authorize_video(vid, request)
    return Response(render_heatmap_png(vid, v), media_type="image/png")


@app.get("/api/videos/{vid}/carried")
def carried(vid: str, request: Request):
    _authorize_video(vid, request)
    return compute_carried(vid)


@app.post("/api/videos/{vid}/plates/scan")
def plates_scan(vid: str, request: Request, region: str | None = None, fallback: bool = True):
    if DEMO_ONLY:
        raise HTTPException(403, "Live plate scanning is disabled in hosted demo mode.")
    v = _authorize_video(vid, request)
    if not is_plates_enabled_for_video(vid):
        raise HTTPException(400, "Number plate detection is disabled for this demo scenario.")
    if v["status"] != "done":
        raise HTTPException(400, "Analyse the video first")
    st = get_job(vid, "plates")
    if st and st.get("state") == "running":
        raise HTTPException(409, "Plate scan already running")
    set_job(vid, "plates", "running", 0.0, error=None, meta={"vehicles": 0, "found": 0, "readable": 0, "stage": "Queued"})
    threading.Thread(target=run_plate_scan, args=(vid, JOB, region, fallback), daemon=True).start()
    return {"ok": True}


@app.get("/api/videos/{vid}/plates/status")
def plates_status(vid: str, request: Request):
    _authorize_video(vid, request)
    if not is_plates_enabled_for_video(vid):
        return {"state": "disabled", "plates_enabled": False, "progress": 0.0, "error": None}
    st = get_job(vid, "plates")
    if st is not None:
        return {"plates_enabled": True, **st}
    n = q("SELECT COUNT(*) n FROM plate_results WHERE vid=?", (vid,))[0]["n"]
    return {"plates_enabled": True, "state": "done" if n else "idle", "progress": 1.0 if n else 0.0, "error": None}


@app.get("/api/videos/{vid}/plates")
def plates_list(vid: str, request: Request):
    """Return one consensus plate result per vehicle track, sorted by reliability."""
    _authorize_video(vid, request)
    if not is_plates_enabled_for_video(vid):
        return []
    rows = q(
        "SELECT * FROM plate_results WHERE vid=? "
        "ORDER BY CASE status "
        "WHEN 'confirmed' THEN 1 WHEN 'probable' THEN 2 WHEN 'uncertain' THEN 3 "
        "WHEN 'unreadable' THEN 4 ELSE 5 END, ocr_conf DESC, frames_used DESC",
        (vid,),
    )
    out = []
    seen_plates: set[str] = set()
    for r in rows:
        ptxt = (r["plate_text"] or "").strip()
        is_rec = r["status"] in ("confirmed", "probable")
        # Deduplicate fragmented tracks that belong to the same confirmed/probable vehicle plate
        if is_rec and ptxt:
            if ptxt in seen_plates:
                continue
            seen_plates.add(ptxt)
        try:
            corrs = json.loads(r["corrections"]) if r.get("corrections") else []
        except Exception:
            corrs = []
        out.append({
            "id": r["best_read_id"] or r["tid"],
            "vid": r["vid"],
            "tid": r["tid"],
            "cls": r["cls"],
            "text": ptxt,
            "raw_best": r["raw_best"],
            "region_code": r["region_code"],
            "region_label": r["region_label"],
            "region_conf": r["region_conf"],
            "det_conf": r.get("det_conf") or 0.0,
            "ocr_conf": r["ocr_conf"],
            "agreement": r["agreement"],
            "frames_used": r["frames_used"],
            "frames_detected": r["frames_detected"],
            "status": r["status"],
            "readable": 1 if is_rec else 0,
            "reason": r["reason"],
            "corrections": corrs,
            "frame": r["best_frame"],
            "t": r["best_t"] or 0.0,
        })
    return out


@app.get("/api/videos/{vid}/plate-boxes")
def plate_boxes(vid: str, request: Request):
    """Per-frame license plate bounding boxes for live canvas overlay (only when plates are enabled)."""
    _authorize_video(vid, request)
    if not is_plates_enabled_for_video(vid):
        return {"plates_enabled": False, "frames": {}}
    consensus_map = {
        r["tid"]: (r["plate_text"] if r["status"] in ("confirmed", "probable") else "UNREADABLE")
        for r in q("SELECT tid, plate_text, status FROM plate_results WHERE vid=?", (vid,))
    }
    fr: dict[int, list] = defaultdict(list)
    for r in q(
        "SELECT frame, tid, px1, py1, px2, py2, det_conf FROM plate_reads WHERE vid=? ORDER BY frame",
        (vid,),
    ):
        fr[r["frame"]].append([
            r["tid"],
            round(r["px1"]),
            round(r["py1"]),
            round(r["px2"]),
            round(r["py2"]),
            round(r["det_conf"], 3),
            consensus_map.get(r["tid"], ""),
        ])
    return {"plates_enabled": True, "frames": fr}


@app.get("/api/videos/{vid}/plates/{tid}/reads")
def plate_reads_for_track(vid: str, tid: int, request: Request):
    _authorize_video(vid, request)
    if not is_plates_enabled_for_video(vid):
        return []
    return q(
        "SELECT id, frame, t, det_conf, quality, raw_text, norm_text, ocr_conf, ocr_engine, "
        "region_pred, region_prob, readable, reason "
        "FROM plate_reads WHERE vid=? AND tid=? ORDER BY quality DESC",
        (vid, tid),
    )


def _plate_file(pid: int, kind: str, request: Request):
    r = q("SELECT vid, tid, frame FROM plate_reads WHERE id=?", (pid,))
    if not r:
        r = q("SELECT vid, tid, frame FROM plates WHERE rowid=?", (pid,))
    if not r:
        raise HTTPException(404, "Plate record not found")
    _authorize_video(r[0]["vid"], request)
    if not is_plates_enabled_for_video(r[0]["vid"]):
        raise HTTPException(404, "Plate data not enabled for this demo")
    p = DATA / "plates" / f"{r[0]['vid']}_{r[0]['tid']}_{r[0]['frame']}_{kind}.jpg"
    if not p.exists() and kind == "raw":
        p = DATA / "plates" / f"{r[0]['vid']}_{r[0]['tid']}_{r[0]['frame']}_crop.jpg"
    if not p.exists():
        raise HTTPException(404, "Plate image not found")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/plates/{pid}/crop")
def plate_crop(pid: int, request: Request):
    return _plate_file(pid, "crop", request)


@app.get("/api/plates/{pid}/raw")
def plate_raw(pid: int, request: Request):
    return _plate_file(pid, "raw", request)


@app.get("/api/plates/{pid}/frame")
def plate_frame(pid: int, request: Request):
    return _plate_file(pid, "frame", request)


# Serve ONLY the built React static bundle (NEVER mounts data/ or uploads/)
_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _DIST.exists():
    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="static")
