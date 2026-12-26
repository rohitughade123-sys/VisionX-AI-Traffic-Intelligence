"""Precomputed interactive Try Demo registry with per-demo feature separation."""
from __future__ import annotations

import json
from typing import Any

from db import DATA, q

MANIFEST_PATH = DATA / "demos" / "manifest.json"


def load_raw_manifest() -> list[dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return []
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def get_demo_config(vid: str) -> dict[str, Any] | None:
    for item in load_raw_manifest():
        if item.get("video_id") == vid:
            return item
    return None


def is_plates_enabled_for_video(vid: str) -> bool:
    """Return False for curated demos with plates_enabled=False; True otherwise."""
    cfg = get_demo_config(vid)
    if cfg is not None:
        return bool(cfg.get("plates_enabled", False))
    return True


def load_demos() -> list[dict[str, Any]]:
    items = load_raw_manifest()
    out: list[dict[str, Any]] = []
    for item in items:
        vid = item.get("video_id")
        if not vid:
            continue
        v = q(
            "SELECT id, name, fps, width, height, frames, duration, status, device FROM videos WHERE id=?",
            (vid,),
        )
        if not v or v[0]["status"] != "done":
            continue
        plates_enabled = bool(item.get("plates_enabled", False))
        tracks_n = q("SELECT COUNT(*) n FROM tracks WHERE vid=?", (vid,))[0]["n"]
        vehicles_n = q(
            "SELECT COUNT(*) n FROM tracks WHERE vid=? AND cls IN ('bicycle','car','motorcycle','bus','truck')",
            (vid,),
        )[0]["n"]
        people_n = q("SELECT COUNT(*) n FROM tracks WHERE vid=? AND cls='person'", (vid,))[0]["n"]

        stats: dict[str, Any] = {
            "tracks": tracks_n,
            "vehicles": vehicles_n,
            "people": people_n,
        }
        if plates_enabled:
            recognised_n = q(
                "SELECT COUNT(DISTINCT plate_text) n FROM plate_results WHERE vid=? AND status IN ('confirmed','probable') AND plate_text != ''",
                (vid,),
            )[0]["n"]
            unreadable_n = q(
                "SELECT COUNT(*) n FROM plate_results WHERE vid=? AND status IN ('unreadable','uncertain')",
                (vid,),
            )[0]["n"]
            plates_n = recognised_n + unreadable_n
            stats.update({
                "plates_detected": plates_n,
                "plates_recognised": recognised_n,
                "plates_unreadable": unreadable_n,
            })

        out.append({
            **item,
            "plates_enabled": plates_enabled,
            "default_speed": float(item.get("default_speed", 1.0)),
            "video": v[0],
            "stats": stats,
        })
    return out


def save_demo_manifest(items: list[dict[str, Any]]):
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")
