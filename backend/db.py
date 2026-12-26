"""SQLite persistence layer with WAL mode, busy timeout, and safe migrations."""
import json
import os
import sqlite3
import time
from pathlib import Path

DATA = Path(os.environ.get("VISIONX_DATA", str(Path(__file__).resolve().parent.parent / "data")))
for _d in ("videos", "annotated", "crops", "plates", "models", "demos"):
    (DATA / _d).mkdir(parents=True, exist_ok=True)

DB = DATA / "vision.db"


def connect():
    c = sqlite3.connect(DB, timeout=30.0, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    c.execute("PRAGMA busy_timeout=30000")
    return c


def q(sql: str, args=(), many=None):
    c = connect()
    try:
        if many is not None:
            c.executemany(sql, many)
            rows = []
        else:
            rows = [dict(r) for r in c.execute(sql, args).fetchall()]
        c.commit()
        return rows
    finally:
        c.close()


def q_insert(sql: str, args=()) -> int:
    c = connect()
    try:
        cur = c.execute(sql, args)
        c.commit()
        return int(cur.lastrowid or 0)
    finally:
        c.close()


def init_db():
    q(
        "CREATE TABLE IF NOT EXISTS videos("
        "id TEXT PRIMARY KEY, name TEXT, path TEXT, fps REAL, width INT, height INT, "
        "frames INT, duration REAL, status TEXT, progress REAL DEFAULT 0, error TEXT, device TEXT, "
        "is_demo INT DEFAULT 0, owner_session TEXT, created_at REAL)"
    )
    # Safe additive migrations for existing databases
    existing_cols = {r["name"] for r in q("PRAGMA table_info(videos)")}
    if "is_demo" not in existing_cols:
        q("ALTER TABLE videos ADD COLUMN is_demo INT DEFAULT 0")
    if "owner_session" not in existing_cols:
        q("ALTER TABLE videos ADD COLUMN owner_session TEXT")
    if "created_at" not in existing_cols:
        q("ALTER TABLE videos ADD COLUMN created_at REAL")

    # Sync is_demo flag from demos/manifest.json so curated demos are always marked cleanly
    manifest_p = DATA / "demos" / "manifest.json"
    if manifest_p.exists():
        try:
            demo_ids = [d["video_id"] for d in json.loads(manifest_p.read_text(encoding="utf-8")) if d.get("video_id")]
            for did in demo_ids:
                q("UPDATE videos SET is_demo=1, owner_session=NULL WHERE id=?", (did,))
        except Exception:
            pass
    q(
        "CREATE TABLE IF NOT EXISTS dets("
        "vid TEXT, frame INT, t REAL, tid INT, cls TEXT, conf REAL, "
        "x1 REAL, y1 REAL, x2 REAL, y2 REAL)"
    )
    q("CREATE INDEX IF NOT EXISTS i_d ON dets(vid, tid)")
    q("CREATE INDEX IF NOT EXISTS i_df ON dets(vid, frame)")

    # Legacy plates table kept intact for backwards compatibility with baseline data
    q(
        "CREATE TABLE IF NOT EXISTS plates("
        "vid TEXT, tid INT, frame INT, t REAL, px1 REAL, py1 REAL, px2 REAL, py2 REAL, "
        "det_conf REAL, text TEXT, ocr_conf REAL, readable INT, reason TEXT)"
    )

    # Persistent job state (survives restarts; tracks both 'analyze' and 'plates')
    q(
        "CREATE TABLE IF NOT EXISTS jobs("
        "vid TEXT, kind TEXT, state TEXT, progress REAL DEFAULT 0, error TEXT, "
        "meta TEXT, updated_at REAL, PRIMARY KEY(vid, kind))"
    )

    # Track summary with confidence-weighted voted class
    q(
        "CREATE TABLE IF NOT EXISTS tracks("
        "vid TEXT, tid INT, cls TEXT, raw_classes TEXT, first_frame INT, last_frame INT, "
        "first_t REAL, last_t REAL, n INT, max_conf REAL, avg_conf REAL, max_w REAL, max_h REAL, "
        "PRIMARY KEY(vid, tid))"
    )

    # Individual frame plate readings (evidence per vehicle track)
    q(
        "CREATE TABLE IF NOT EXISTS plate_reads("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, vid TEXT, tid INT, frame INT, t REAL, "
        "px1 REAL, py1 REAL, px2 REAL, py2 REAL, det_conf REAL, quality REAL, "
        "raw_text TEXT, norm_text TEXT, char_probs TEXT, ocr_conf REAL, ocr_engine TEXT, "
        "region_pred TEXT, region_prob REAL, readable INT, reason TEXT)"
    )
    q("CREATE INDEX IF NOT EXISTS i_pr ON plate_reads(vid, tid)")

    # Consensus plate result: one authoritative record per vehicle track
    q(
        "CREATE TABLE IF NOT EXISTS plate_results("
        "vid TEXT, tid INT, cls TEXT, plate_text TEXT, raw_best TEXT, "
        "region_code TEXT, region_label TEXT, region_conf REAL, det_conf REAL DEFAULT 0, ocr_conf REAL, "
        "agreement REAL, frames_used INT, frames_detected INT, status TEXT, reason TEXT, "
        "corrections TEXT, best_read_id INT, best_frame INT, best_t REAL, "
        "PRIMARY KEY(vid, tid))"
    )
    pr_cols = {r["name"] for r in q("PRAGMA table_info(plate_results)")}
    if "det_conf" not in pr_cols:
        q("ALTER TABLE plate_results ADD COLUMN det_conf REAL DEFAULT 0")

    # Mark any interrupted in-flight jobs as failed on startup
    q("UPDATE videos SET status='failed', error='Interrupted by server restart' WHERE status='processing'")
    q("UPDATE jobs SET state='failed', error='Interrupted by server restart', updated_at=? WHERE state='running'", (time.time(),))


def set_job(vid: str, kind: str, state: str, progress: float = 0.0, error: str | None = None, meta: dict | None = None):
    q(
        "INSERT INTO jobs(vid, kind, state, progress, error, meta, updated_at) "
        "VALUES(?,?,?,?,?,?,?) "
        "ON CONFLICT(vid, kind) DO UPDATE SET "
        "state=excluded.state, progress=excluded.progress, error=excluded.error, "
        "meta=COALESCE(excluded.meta, jobs.meta), updated_at=excluded.updated_at",
        (vid, kind, state, float(progress), error, json.dumps(meta) if meta is not None else None, time.time()),
    )


def get_job(vid: str, kind: str) -> dict | None:
    rows = q("SELECT * FROM jobs WHERE vid=? AND kind=?", (vid, kind))
    if not rows:
        return None
    r = rows[0]
    meta = {}
    if r.get("meta"):
        try:
            meta = json.loads(r["meta"])
        except Exception:
            meta = {}
    return {
        "state": r["state"],
        "progress": r["progress"] or 0.0,
        "error": r["error"],
        "updated_at": r["updated_at"],
        **meta,
    }


def rebuild_tracks_for_video(vid: str):
    """Compute confidence-weighted majority class vote per track and store in tracks table."""
    rows = q(
        "SELECT tid, cls, frame, t, conf, (x2-x1) w, (y2-y1) h FROM dets WHERE vid=? ORDER BY tid, frame",
        (vid,),
    )
    by_tid: dict[int, list[dict]] = {}
    for r in rows:
        by_tid.setdefault(r["tid"], []).append(r)

    q("DELETE FROM tracks WHERE vid=?", (vid,))
    inserts = []
    for tid, items in by_tid.items():
        scores: dict[str, float] = {}
        counts: dict[str, int] = {}
        for it in items:
            c = it["cls"]
            scores[c] = scores.get(c, 0.0) + float(it["conf"])
            counts[c] = counts.get(c, 0) + 1
        voted_cls = max(scores.items(), key=lambda kv: kv[1])[0]
        inserts.append((
            vid,
            tid,
            voted_cls,
            json.dumps(counts),
            items[0]["frame"],
            items[-1]["frame"],
            items[0]["t"],
            items[-1]["t"],
            len(items),
            max(it["conf"] for it in items),
            sum(it["conf"] for it in items) / len(items),
            max(it["w"] for it in items),
            max(it["h"] for it in items),
        ))
    if inserts:
        q(
            "INSERT INTO tracks(vid, tid, cls, raw_classes, first_frame, last_frame, "
            "first_t, last_t, n, max_conf, avg_conf, max_w, max_h) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            many=inserts,
        )


def clear_video_plates(vid: str):
    """Remove all plate DB rows and plate image files for a video."""
    q("DELETE FROM plates WHERE vid=?", (vid,))
    q("DELETE FROM plate_reads WHERE vid=?", (vid,))
    q("DELETE FROM plate_results WHERE vid=?", (vid,))
    for p in (DATA / "plates").glob(f"{vid}_*"):
        p.unlink(missing_ok=True)


def clear_video_analysis(vid: str):
    """Remove stale detections, tracks, crops, and plate results before re-analysis."""
    q("DELETE FROM dets WHERE vid=?", (vid,))
    q("DELETE FROM tracks WHERE vid=?", (vid,))
    for p in (DATA / "crops").glob(f"{vid}_*"):
        p.unlink(missing_ok=True)
    clear_video_plates(vid)


def delete_video_completely(vid: str) -> int:
    """Permanently delete a video's DB records, source file, annotated video, crops, and plate images."""
    rows = q("SELECT path FROM videos WHERE id=?", (vid,))
    src_path = Path(rows[0]["path"]) if rows and rows[0].get("path") else None
    clear_video_analysis(vid)
    q("DELETE FROM jobs WHERE vid=?", (vid,))
    q("DELETE FROM videos WHERE id=?", (vid,))

    removed = 0
    for p in (src_path, DATA / "annotated" / f"{vid}.mp4"):
        if p and p.exists():
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def cleanup_orphaned_and_abandoned_files(max_abandoned_age_hours: float = 24.0) -> dict[str, int]:
    """
    Safely clean up:
      1. Abandoned non-demo uploads stuck in 'uploaded' or 'failed' older than max_abandoned_age_hours.
      2. Orphaned files in data/videos, data/annotated, data/crops, data/plates not referenced by any DB video.
    Curated demo videos (is_demo=1) are never touched.
    """
    cutoff = time.time() - max_abandoned_age_hours * 3600.0
    abandoned = q(
        "SELECT id FROM videos WHERE COALESCE(is_demo, 0)=0 "
        "AND status IN ('uploaded', 'failed') AND created_at IS NOT NULL AND created_at < ?",
        (cutoff,),
    )
    abandoned_removed = 0
    for r in abandoned:
        delete_video_completely(r["id"])
        abandoned_removed += 1

    valid_rows = q("SELECT id, path FROM videos")
    valid_ids = {r["id"] for r in valid_rows}
    valid_paths = {Path(r["path"]).resolve() for r in valid_rows if r.get("path")}

    orphans_removed = 0
    # Clean orphaned source videos
    for p in (DATA / "videos").glob("*"):
        if p.is_file() and p.resolve() not in valid_paths and p.stem not in valid_ids:
            p.unlink(missing_ok=True)
            orphans_removed += 1
    # Clean orphaned annotated MP4s
    for p in (DATA / "annotated").glob("*.mp4"):
        if p.is_file() and p.stem not in valid_ids:
            p.unlink(missing_ok=True)
            orphans_removed += 1
    # Clean orphaned crops & plate images (named <vid>_...)
    for folder in (DATA / "crops", DATA / "plates"):
        for p in folder.glob("*"):
            if not p.is_file():
                continue
            vid_prefix = p.name.split("_", 1)[0]
            if vid_prefix not in valid_ids:
                p.unlink(missing_ok=True)
                orphans_removed += 1

    return {"abandoned_videos": abandoned_removed, "orphaned_files": orphans_removed}
