"""Traffic analytics: counts, timelines, jitter-free counting line, heatmaps, carried objects."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import cv2
import numpy as np

from db import q, rebuild_tracks_for_video
from tracking import VEH


def ensure_tracks(vid: str):
    if not q("SELECT 1 FROM tracks WHERE vid=? LIMIT 1", (vid,)):
        if q("SELECT 1 FROM dets WHERE vid=? LIMIT 1", (vid,)):
            rebuild_tracks_for_video(vid)


def compute_line_crossings(
    vid: str,
    width: int,
    height: int,
    lx1: float,
    ly1: float,
    lx2: float,
    ly2: float,
    deadzone: float = 0.015,
) -> dict[str, Any]:
    """
    Count segment crossings with a signed-distance hysteresis deadzone so bounding-box jitter
    near the counting line never triggers duplicate counts.
    Also checks segment projection so crossings far outside the drawn segment are ignored.
    """
    ensure_tracks(vid)
    tid_cls = {r["tid"]: r["cls"] for r in q("SELECT tid, cls FROM tracks WHERE vid=?", (vid,))}

    dx, dy = lx2 - lx1, ly2 - ly1
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-5:
        return {"by_class": {}, "total_in": 0, "total_out": 0}

    last_side: dict[int, int] = {}
    counted_dirs: set[tuple[int, str]] = set()
    cnt: dict[str, dict[str, int]] = defaultdict(lambda: {"in": 0, "out": 0})

    for r in q(
        "SELECT tid, (x1+x2)/2.0 cx, y2 cy FROM dets WHERE vid=? ORDER BY tid, frame",
        (vid,),
    ):
        tid = r["tid"]
        nx, ny = r["cx"] / max(width, 1), r["cy"] / max(height, 1)
        # Signed perpendicular distance from line in normalized [0,1] coords
        cross = dx * (ny - ly1) - dy * (nx - lx1)
        dist = cross / seg_len
        # Ignore points within hysteresis deadzone
        if abs(dist) < deadzone:
            continue
        # Check projection along the drawn segment (with small 15% margin at ends)
        proj = ((nx - lx1) * dx + (ny - ly1) * dy) / (seg_len * seg_len)
        if proj < -0.15 or proj > 1.15:
            continue

        sg = 1 if dist > 0 else -1
        if tid in last_side and last_side[tid] != sg:
            direction = "in" if sg > 0 else "out"
            # Prevent a single track from jitter-counting the same direction repeatedly
            if (tid, direction) not in counted_dirs:
                cls_name = tid_cls.get(tid, "unknown")
                cnt[cls_name][direction] += 1
                counted_dirs.add((tid, direction))
        last_side[tid] = sg

    by_cls = {k: dict(v) for k, v in cnt.items()}
    return {
        "by_class": by_cls,
        "total_in": sum(v["in"] for v in by_cls.values()),
        "total_out": sum(v["out"] for v in by_cls.values()),
    }


def compute_analytics(
    vid: str,
    video: dict[str, Any],
    lx1: float | None = None,
    ly1: float | None = None,
    lx2: float | None = None,
    ly2: float | None = None,
) -> dict[str, Any]:
    ensure_tracks(vid)
    # Use voted classes from tracks table so class-switching tracks are counted cleanly once
    by = q(
        "SELECT cls, COUNT(*) tracks, SUM(n) detections FROM tracks WHERE vid=? GROUP BY cls ORDER BY tracks DESC",
        (vid,),
    )
    vq = ",".join(f"'{c}'" for c in VEH)
    tl = q(
        f"SELECT CAST(d.t AS INT) s, "
        f"COUNT(DISTINCT d.tid) objects, "
        f"COUNT(DISTINCT CASE WHEN t.cls='person' THEN d.tid END) people, "
        f"COUNT(DISTINCT CASE WHEN t.cls IN ({vq}) THEN d.tid END) vehicles "
        f"FROM dets d JOIN tracks t ON d.vid=t.vid AND d.tid=t.tid "
        f"WHERE d.vid=? GROUP BY s ORDER BY s",
        (vid,),
    )

    total_dets = sum(b["detections"] for b in by)
    unique_tracks = sum(b["tracks"] for b in by)
    people_cnt = sum(b["tracks"] for b in by if b["cls"] == "person")
    veh_cnt = sum(b["tracks"] for b in by if b["cls"] in VEH)

    # Peak traffic density & average objects per second
    peak_sec = max(tl, key=lambda x: x["objects"]) if tl else None
    avg_obj = round(sum(x["objects"] for x in tl) / len(tl), 1) if tl else 0.0

    res: dict[str, Any] = {
        "total_detections": total_dets,
        "unique_tracks": unique_tracks,
        "by_class": by,
        "people": people_cnt,
        "vehicles": veh_cnt,
        "avg_objects_per_sec": avg_obj,
        "peak_second": peak_sec["s"] if peak_sec else None,
        "peak_objects": peak_sec["objects"] if peak_sec else 0,
        "timeline": tl,
        "line": None,
        "line_totals": None,
    }
    if None not in (lx1, ly1, lx2, ly2):
        lc = compute_line_crossings(vid, int(video["width"]), int(video["height"]), lx1, ly1, lx2, ly2)
        res["line"] = lc["by_class"]
        res["line_totals"] = {"in": lc["total_in"], "out": lc["total_out"]}
    return res


def render_heatmap_png(vid: str, video: dict[str, Any]) -> bytes:
    rows = q("SELECT (x1+x2)/2.0 cx, y2 cy FROM dets WHERE vid=?", (vid,))
    g = np.zeros((72, 128), np.float32)
    if rows:
        a = np.array([[r["cx"], r["cy"]] for r in rows], dtype=np.float32)
        np.add.at(
            g,
            (
                np.clip(a[:, 1] / max(video["height"], 1) * 72, 0, 71).astype(int),
                np.clip(a[:, 0] / max(video["width"], 1) * 128, 0, 127).astype(int),
            ),
            1,
        )
    g = cv2.GaussianBlur(g, (0, 0), 2)
    if g.max() > 0:
        g /= g.max()
    u8 = cv2.resize((g * 255).astype(np.uint8), (640, max(64, int(640 * video["height"] / max(video["width"], 1)))))
    col = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    alpha = np.clip(u8.astype(int) * 1.3, 0, 200).astype(np.uint8)
    png = cv2.imencode(".png", cv2.merge([col[..., 0], col[..., 1], col[..., 2], alpha]))[1]
    return png.tobytes()


def compute_carried(vid: str) -> list[dict[str, Any]]:
    """Object counts as carried only if its centre stays inside one person's box for >=10 frames and >=50% of its frames."""
    by = defaultdict(lambda: ([], []))
    ocls: dict[int, str] = {}
    onum: dict[int, int] = defaultdict(int)
    for r in q(
        "SELECT frame, tid, cls, x1, y1, x2, y2 FROM dets "
        "WHERE vid=? AND cls IN ('person','backpack','handbag','suitcase') ORDER BY frame",
        (vid,),
    ):
        by[r["frame"]][0 if r["cls"] == "person" else 1].append(r)

    pair: dict[tuple[int, int], int] = defaultdict(int)
    for ps, os_ in by.values():
        for o in os_:
            onum[o["tid"]] += 1
            ocls[o["tid"]] = o["cls"]
            cx, cy = (o["x1"] + o["x2"]) / 2.0, (o["y1"] + o["y2"]) / 2.0
            oa = (o["x2"] - o["x1"]) * (o["y2"] - o["y1"])
            cands = [
                p
                for p in ps
                if p["x1"] <= cx <= p["x2"]
                and p["y1"] <= cy <= p["y2"]
                and oa < 0.6 * (p["x2"] - p["x1"]) * (p["y2"] - p["y1"])
            ]
            if cands:
                closest = min(cands, key=lambda p: abs((p["x1"] + p["x2"]) / 2.0 - cx))
                pair[(closest["tid"], o["tid"])] += 1

    best: dict[int, dict[str, Any]] = {}
    for (p, o), n in pair.items():
        if n >= 10 and n / onum[o] >= 0.5 and (o not in best or n > best[o]["frames"]):
            best[o] = {"person": p, "object": o, "cls": ocls[o], "frames": n, "ratio": round(n / onum[o], 2)}
    return list(best.values())
