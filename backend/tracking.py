"""YOLO + FPS-aware ByteTrack video analysis pipeline with H.264 browser-playable output."""
from __future__ import annotations

import gc
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from db import DATA, clear_video_analysis, q, rebuild_tracks_for_video, set_job

WEIGHTS = os.environ.get("YOLO_WEIGHTS", str(Path(__file__).resolve().parent / "yolo11s.pt"))
CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    24: "backpack",
    26: "handbag",
    28: "suitcase",
}
VEH = ("bicycle", "car", "motorcycle", "bus", "truck")


def crop_img(img: np.ndarray, x1: float, y1: float, x2: float, y2: float, pad: float = 0.1) -> np.ndarray | None:
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    a, b = max(0, int(x1 - bw * pad)), max(0, int(y1 - bh * pad))
    c, d = min(w, int(x2 + bw * pad)), min(h, int(y2 + bh * pad))
    cr = img[b:d, a:c]
    if cr.size == 0:
        return None
    s = max(1.0, 320.0 / max(cr.shape[:2]))
    return cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1.0 else cr


def write_tracker_yaml(fps: float, out_dir: Path) -> Path:
    """Create an FPS-scaled ByteTrack YAML so occlusion buffer stays ~2.5 seconds regardless of FPS."""
    buf = max(30, min(180, int(round(fps * 2.5))))
    cfg = (
        "tracker_type: bytetrack\n"
        "track_high_thresh: 0.28\n"
        "track_low_thresh: 0.10\n"
        "new_track_thresh: 0.35\n"
        f"track_buffer: {buf}\n"
        "match_thresh: 0.80\n"
        "fuse_score: True\n"
    )
    p = out_dir / f"bytetrack_fps{int(round(fps))}.yaml"
    p.write_text(cfg, encoding="utf-8")
    return p


class _VideoEncoder:
    """Writes H.264 MP4 via ffmpeg (browser-playable, compact) with automatic OpenCV mp4v fallback."""

    def __init__(self, out_path: Path, fps: float, width: int, height: int, max_width: int = 1280):
        self.out_path = out_path
        self.in_w, self.in_h = width, height
        if width > max_width:
            scale = max_width / width
            self.out_w = (int(round(width * scale)) // 2) * 2
            self.out_h = (int(round(height * scale)) // 2) * 2
        else:
            self.out_w = (width // 2) * 2
            self.out_h = (height // 2) * 2

        self.proc = None
        self.cv_writer = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.out_w}x{self.out_h}",
                "-r",
                f"{fps:.3f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except Exception:
                self.proc = None

        if self.proc is None:
            self.cv_writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (self.out_w, self.out_h),
            )

    def write(self, frame: np.ndarray):
        if frame.shape[1] != self.out_w or frame.shape[0] != self.out_h:
            frame = cv2.resize(frame, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
        if self.proc is not None and self.proc.stdin is not None:
            self.proc.stdin.write(frame.tobytes())
        elif self.cv_writer is not None:
            self.cv_writer.write(frame)

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
            self.proc = None
        if self.cv_writer is not None:
            self.cv_writer.release()
            self.cv_writer = None


def run_analysis(vid: str, imgsz: int, job_lock, weights: str | None = None):
    """Run YOLO + FPS-aware ByteTrack on a video, saving detections, voted tracks, crops, and H.264 annotated MP4."""
    model = None
    with job_lock:
        try:
            import torch
            from ultralytics import YOLO

            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            v_rows = q("SELECT * FROM videos WHERE id=?", (vid,))
            if not v_rows:
                raise ValueError(f"Video {vid} not found")
            v = v_rows[0]
            dev_name = "CPU" if dev == "cpu" else torch.cuda.get_device_name(0)
            q("UPDATE videos SET device=?, status='processing', progress=0, error=NULL WHERE id=?", (dev_name, vid))
            set_job(vid, "analyze", "running", 0.0, meta={"device": dev_name, "imgsz": imgsz})

            clear_video_analysis(vid)

            model_path = weights or WEIGHTS
            model = YOLO(model_path)
            fps = float(v["fps"] or 30.0)
            total_frames = max(1, int(v["frames"] or 1))

            with tempfile.TemporaryDirectory() as tmpdir:
                tracker_yaml = str(write_tracker_yaml(fps, Path(tmpdir)))
                cap = cv2.VideoCapture(v["path"])
                encoder = _VideoEncoder(DATA / "annotated" / f"{vid}.mp4", fps, int(v["width"]), int(v["height"]))

                best: dict[int, tuple[float, np.ndarray]] = {}
                buf: list[tuple] = []
                i = 0
                last_t = -1.0

                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    t_sec = pos_ms / 1000.0 if pos_ms and pos_ms > 0 else (i / fps)
                    if t_sec < last_t:
                        t_sec = i / fps
                    last_t = t_sec

                    # Lower predictor conf (0.12) so ByteTrack's second-stage recovery (0.10-0.28) actually works
                    r = model.track(
                        fr,
                        persist=True,
                        tracker=tracker_yaml,
                        imgsz=imgsz,
                        device=dev,
                        classes=list(CLASSES),
                        conf=0.12,
                        iou=0.55,
                        verbose=False,
                    )[0]

                    ann = fr.copy()
                    if r.boxes is not None and r.boxes.id is not None:
                        for (x1, y1, x2, y2), tid, c, k in zip(
                            r.boxes.xyxy.tolist(),
                            r.boxes.id.int().tolist(),
                            r.boxes.conf.tolist(),
                            r.boxes.cls.int().tolist(),
                        ):
                            cls_name = CLASSES.get(k, str(k))
                            buf.append((vid, i, t_sec, tid, cls_name, c, x1, y1, x2, y2))
                            col = tuple(int(z) for z in np.random.RandomState(tid).randint(60, 255, 3))
                            cv2.rectangle(ann, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                            cv2.putText(
                                ann,
                                f"{cls_name} #{tid}",
                                (int(x1), max(16, int(y1) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                col,
                                2,
                            )
                            score = c * (x2 - x1) * (y2 - y1)
                            if tid not in best or score > best[tid][0]:
                                cr = crop_img(fr, x1, y1, x2, y2)
                                if cr is not None:
                                    best[tid] = (score, cr)

                    encoder.write(ann)
                    i += 1
                    if len(buf) >= 250:
                        q("INSERT INTO dets VALUES(?,?,?,?,?,?,?,?,?,?)", many=buf)
                        buf = []
                    if i % 15 == 0:
                        prog = min(0.96, i / total_frames)
                        q("UPDATE videos SET progress=? WHERE id=?", (prog, vid))
                        set_job(vid, "analyze", "running", prog)

                if buf:
                    q("INSERT INTO dets VALUES(?,?,?,?,?,?,?,?,?,?)", many=buf)
                cap.release()
                encoder.close()

                for tid, (_, cr) in best.items():
                    cv2.imwrite(str(DATA / "crops" / f"{vid}_{tid}.jpg"), cr)

                rebuild_tracks_for_video(vid)
                q("UPDATE videos SET status='done', progress=1 WHERE id=?", (vid,))
                set_job(vid, "analyze", "done", 1.0, meta={"device": dev_name, "frames_processed": i, "weights": str(model_path)})
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            q("UPDATE videos SET status='failed', error=? WHERE id=?", (err, vid))
            set_job(vid, "analyze", "failed", 0.0, error=err)
        finally:
            del model
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
