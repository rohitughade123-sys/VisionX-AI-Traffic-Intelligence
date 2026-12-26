"""Export a clean, privacy-safe demo bundle containing ONLY curated VisionX demos (zero personal uploads)."""
from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

from db import DATA, DB


def export_demo_bundle(out_dir: Path | None = None) -> Path:
    dst = out_dir or (DATA / "demo_bundle")
    if dst.exists():
        shutil.rmtree(dst)
    for sub in ("annotated", "crops", "plates", "demos"):
        (dst / sub).mkdir(parents=True, exist_ok=True)

    manifest_src = DATA / "demos" / "manifest.json"
    if not manifest_src.exists():
        raise FileNotFoundError("data/demos/manifest.json not found")
    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    demo_ids = [d["video_id"] for d in manifest if d.get("video_id")]
    shutil.copy2(manifest_src, dst / "demos" / "manifest.json")

    # Copy ONLY annotated H.264 MP4s (not raw source uploads), crops, and plates for curated demo IDs
    for did in demo_ids:
        ann = DATA / "annotated" / f"{did}.mp4"
        if ann.exists():
            shutil.copy2(ann, dst / "annotated" / f"{did}.mp4")
        for p in (DATA / "crops").glob(f"{did}_*"):
            shutil.copy2(p, dst / "crops" / p.name)
        for p in (DATA / "plates").glob(f"{did}_*"):
            shutil.copy2(p, dst / "plates" / p.name)

    # Create a fresh SQLite DB containing ONLY curated demo rows (zero personal data)
    src_conn = sqlite3.connect(DB)
    dst_conn = sqlite3.connect(dst / "vision.db")
    for (sql,) in src_conn.execute(
        "SELECT sql FROM sqlite_master WHERE type IN ('table','index') AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
    ):
        dst_conn.execute(sql)

    placeholders = ",".join("?" for _ in demo_ids)
    # Copy videos with path cleared so no local Windows filesystem paths leak into deployment
    vid_rows = src_conn.execute(f"SELECT * FROM videos WHERE id IN ({placeholders})", demo_ids).fetchall()
    vid_cols = [d[0] for d in src_conn.execute("SELECT * FROM videos LIMIT 1").description]
    path_idx = vid_cols.index("path")
    owner_idx = vid_cols.index("owner_session") if "owner_session" in vid_cols else None
    clean_vids = []
    for row in vid_rows:
        lst = list(row)
        lst[path_idx] = ""
        if owner_idx is not None:
            lst[owner_idx] = None
        clean_vids.append(tuple(lst))
    dst_conn.executemany(f"INSERT INTO videos VALUES({','.join('?' for _ in vid_cols)})", clean_vids)

    for tbl in ("dets", "tracks", "plate_reads", "plate_results", "jobs"):
        rows = src_conn.execute(f"SELECT * FROM {tbl} WHERE vid IN ({placeholders})", demo_ids).fetchall()
        if rows:
            dst_conn.executemany(f"INSERT INTO {tbl} VALUES({','.join('?' for _ in rows[0])})", rows)

    dst_conn.commit()
    dst_conn.close()
    src_conn.close()
    return dst


if __name__ == "__main__":
    out = export_demo_bundle()
    print(f"Exported clean demo bundle to: {out}")
