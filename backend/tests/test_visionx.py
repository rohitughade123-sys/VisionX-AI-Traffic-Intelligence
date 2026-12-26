"""Automated unit and API tests for VisionX backend."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from main import app
from plates.consensus import build_consensus
from plates.detector import assign_plates_to_vehicles, is_plausible_plate_in_vehicle
from plates.regions import clean_plate_text, validate_plate


def test_clean_plate_text_strips_ind_noise():
    assert clean_plate_text("IND TS 09 EA 1234") == "TS09EA1234"
    assert clean_plate_text("MH-12-DE-1433") == "MH12DE1433"
    assert clean_plate_text("AB12 CDE") == "AB12CDE"


def test_validate_indian_standard_and_lookalikes():
    # Exact Indian plate
    r = validate_plate("TS09EA4567")
    assert r.valid and r.region_code == "IN" and r.text == "TS09EA4567" and not r.corrections

    # Lookalike O/0 and B/8 in digit positions (low char prob allows correction)
    r2 = validate_plate("MH12DE14B0", char_probs=[0.95] * 8 + [0.60, 0.95])
    assert r2.valid and r2.region_code == "IN" and r2.text == "MH12DE1480"
    assert len(r2.corrections) == 1

    # Invalid Indian state code rejected as IN
    r3 = validate_plate("ZZ09EA4567")
    assert r3.region_code != "IN"


def test_validate_indian_bh_series():
    r = validate_plate("23BH4567AB")
    assert r.valid and r.region_code == "IN-BH" and r.text == "23BH4567AB"


def test_validate_international_and_unknown_fallback():
    uk = validate_plate("AB12CDE")
    assert uk.valid and uk.region_code == "GB"

    tr = validate_plate("06DUM839")
    assert tr.valid and tr.region_code == "TR"

    tr_taxi = validate_plate("06T3403")
    assert tr_taxi.valid and tr_taxi.region_code == "TR"

    es = validate_plate("1234BCD")
    assert es.valid and es.region_code == "EU-ES"

    # Brand names and truck banners must be rejected
    assert validate_plate("PEUGEOT").text == ""
    assert validate_plate("GOODSCARRIER").text == ""

    # Unknown international plate must NOT be blindly mutated or erased
    unk = validate_plate("X99K8821")
    assert not unk.valid
    assert unk.text == "X99K8821"
    assert unk.corrections == []


def test_multi_frame_consensus_voting():
    reads = [
        {"id": 1, "frame": 10, "t": 0.3, "quality": 0.8, "norm_text": "TS09EA4567", "char_probs": [0.92] * 10, "ocr_conf": 0.92, "region_pred": "India", "region_prob": 0.9, "box_w": 80},
        {"id": 2, "frame": 20, "t": 0.6, "quality": 0.7, "norm_text": "TS09EA4567", "char_probs": [0.88] * 10, "ocr_conf": 0.88, "region_pred": "India", "region_prob": 0.85, "box_w": 75},
        {"id": 3, "frame": 30, "t": 0.9, "quality": 0.5, "norm_text": "TS09EA4S67", "char_probs": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.45, 0.8, 0.8], "ocr_conf": 0.76, "region_pred": "India", "region_prob": 0.8, "box_w": 65},
    ]
    res = build_consensus(reads)
    assert res.status == "confirmed"
    assert res.plate_text == "TS09EA4567"
    assert res.region_code == "IN"
    assert res.agreement >= 0.85
    assert res.frames_used == 3


def test_consensus_unreadable_when_too_small():
    reads = [
        {"id": 1, "frame": 5, "t": 0.2, "quality": 0.2, "norm_text": "", "char_probs": [], "ocr_conf": 0.0, "region_pred": None, "region_prob": 0.0, "box_w": 20},
    ]
    res = build_consensus(reads)
    assert res.status == "unreadable"
    assert res.plate_text == ""


def test_plate_to_vehicle_association_avoids_neighbors():
    ok, _ = is_plausible_plate_in_vehicle((140, 220, 220, 245), (100, 100, 300, 260))
    assert ok

    # Overlapping foreground (tid=1, y2=300) vs background (tid=2, y2=260)
    vehs = [
        {"tid": 2, "x1": 80, "y1": 80, "x2": 320, "y2": 260},
        {"tid": 1, "x1": 100, "y1": 120, "x2": 280, "y2": 300},
    ]
    pds = [{"abox": (150, 230, 230, 252), "det_conf": 0.9}]
    matched = assign_plates_to_vehicles(pds, vehs)
    assert list(matched.keys()) == [1]


def test_api_health_and_404_handling():
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/videos/nonexistent999").status_code == 404
    assert client.get("/api/videos/nonexistent999/file").status_code == 404
    assert client.get("/api/videos/nonexistent999/plates").status_code == 404


def test_curated_demos_and_plate_separation():
    client = TestClient(app)
    vids = client.get("/api/videos").json()
    ids = {v["id"] for v in vids}
    assert {"demojodh", "demohydr", "demoanpr"}.issubset(ids)
    # Curated demos cannot be deleted
    assert client.delete("/api/videos/demojodh").status_code == 400
    # Jodhpur & Hyderabad must have plates disabled at the API level
    for did in ("demojodh", "demohydr"):
        v = client.get(f"/api/videos/{did}").json()
        assert v["plates_enabled"] is False
        assert client.get(f"/api/videos/{did}/plates").json() == []
        assert client.get(f"/api/videos/{did}/plates/status").json()["state"] == "disabled"
        assert client.post(f"/api/videos/{did}/plates/scan").status_code == 400
    # Demo 3 has plates enabled
    v3 = client.get("/api/videos/demoanpr").json()
    assert v3["plates_enabled"] is True
    assert v3["default_speed"] == 1.0
    assert client.get("/api/videos/demojodh").json()["default_speed"] == 0.5


def test_vpath_annotated_fallback_for_demo_only():
    import main as m

    vp, is_ann = m._vpath({"id": "demojodh", "path": ""})
    assert is_ann is True
    assert vp.endswith("demojodh.mp4")


def test_demo_only_and_session_isolation(monkeypatch):
    import main as m
    from db import delete_video_completely, q

    # Insert a synthetic private non-demo video owned by session "sess_owner_a"
    priv_id = "privtest1"
    q("DELETE FROM videos WHERE id=?", (priv_id,))
    q(
        "INSERT INTO videos(id, name, path, fps, width, height, frames, duration, status, progress, error, device, is_demo, owner_session, created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (priv_id, "private_test.mp4", "", 30.0, 640, 480, 30, 1.0, "uploaded", 0, None, None, 0, "sess_owner_a", 9999999999.0),
    )
    try:
        # 1. In DEMO_ONLY mode, private video is completely invisible and blocked (404)
        monkeypatch.setattr(m, "DEMO_ONLY", True)
        c_pub = TestClient(app)
        pub_ids = {v["id"] for v in c_pub.get("/api/videos").json()}
        assert priv_id not in pub_ids
        assert c_pub.get(f"/api/videos/{priv_id}").status_code == 404
        assert c_pub.get(f"/api/videos/{priv_id}/file").status_code == 404
        assert c_pub.get(f"/api/videos/{priv_id}/plates").status_code == 404

        # 2. In PUBLIC_UPLOADS mode, a different user session cannot see or access User A's private upload
        monkeypatch.setattr(m, "DEMO_ONLY", False)
        monkeypatch.setattr(m, "PUBLIC_UPLOADS", True)
        c_other = TestClient(app)
        c_other.cookies.set(m.SESSION_COOKIE, m._sign_session("sess_other_b"))
        assert priv_id not in {v["id"] for v in c_other.get("/api/videos").json()}
        assert c_other.get(f"/api/videos/{priv_id}").status_code == 404

        # 3. Owner session CAN access and delete their own upload
        c_owner = TestClient(app)
        c_owner.cookies.set(m.SESSION_COOKIE, m._sign_session("sess_owner_a"))
        assert priv_id in {v["id"] for v in c_owner.get("/api/videos").json()}
        assert c_owner.get(f"/api/videos/{priv_id}").status_code == 200
        assert c_owner.delete(f"/api/videos/{priv_id}").status_code == 200
    finally:
        delete_video_completely(priv_id)
