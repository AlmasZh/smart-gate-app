import math
import os
import tempfile

import pytest

# Isolated SQLite DB for standalone API tests (same pattern as test_api.py)
_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_tmp_db.name}")
os.environ["GEMINI_API_KEY"] = ""
os.environ["SMTP_HOST"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app.config import settings  # noqa: E402
from app.gps_geofence import compute_features, predict_gps_trigger  # noqa: E402
from app.main import app  # noqa: E402

HOME_LAT, HOME_LON = settings.HOME_LAT, settings.HOME_LON
M_LAT = 111_320.0
M_LON = 111_320.0 * math.cos(math.radians(HOME_LAT))


def _ll(east_m, north_m):
    return HOME_LAT + north_m / M_LAT, HOME_LON + east_m / M_LON


def _approach_fixes():
    """Vehicle coming from the north (north_m positive -> south heading 180°)."""
    fixes = []
    speed = 12.0  # m/s -> 43 km/h, then slows down
    north = 140.0
    for i in range(14):
        lat, lon = _ll(0.0, north)
        speed_kmh = max(8.0, 43.0 - i * 2.6)
        fixes.append({
            "lat": lat, "lon": lon, "speed_kmh": speed_kmh,
            "heading_deg": 180.0, "accuracy_m": 4.0, "dt_s": 1.0,
        })
        north -= max(3.0, speed_kmh / 3.6)
        if north < 12.0:
            break
    return fixes


def _pass_by_fixes():
    """Drives east along a road 30 m north of the house."""
    fixes = []
    for i in range(12):
        east = -60.0 + i * 12.0
        lat, lon = _ll(east, 30.0)
        fixes.append({
            "lat": lat, "lon": lon, "speed_kmh": 45.0,
            "heading_deg": 90.0, "accuracy_m": 5.0, "dt_s": 1.0,
        })
    return fixes


def test_features_on_approach():
    fixes = _approach_fixes()
    feats = compute_features(fixes[-1], fixes[:-1], HOME_LAT, HOME_LON)
    assert feats["distance_m"] < 45.0
    assert feats["heading_alignment"] > 0.7
    assert feats["closing_speed_ms"] > 0.0
    assert feats["dist_slope_5_ms"] < 0.0


def test_predict_approach_vs_pass_by():
    approach = _approach_fixes()
    res_a = predict_gps_trigger(approach[-1], approach[:-1], HOME_LAT, HOME_LON)
    assert res_a["should_trigger"] is True
    assert res_a["trigger_probability"] > 0.5

    pass_by = _pass_by_fixes()
    res_b = predict_gps_trigger(pass_by[-1], pass_by[:-1], HOME_LAT, HOME_LON)
    assert res_b["should_trigger"] is False
    assert res_b["trigger_probability"] < 0.5


def test_leave_does_not_trigger():
    fixes = []
    north = 8.0
    for i in range(12):
        lat, lon = _ll(0.0, north)
        fixes.append({
            "lat": lat, "lon": lon, "speed_kmh": 5.0 + i * 3.0,
            "heading_deg": 0.0, "accuracy_m": 4.0, "dt_s": 1.0,
        })
        north += (5.0 + i * 3.0) / 3.6
    res = predict_gps_trigger(fixes[-1], fixes[:-1], HOME_LAT, HOME_LON)
    assert res["should_trigger"] is False


def test_gps_event_endpoint():
    with TestClient(app) as client:
        r = client.post(
            "/api/auth/register",
            json={
                "full_name": "GPS Tester",
                "house_name": "Almaty Gate House",
                "email": "gps.tester@example.com",
                "password": "password123",
            },
        )
        assert r.status_code == 201
        token = r.json()["access_token"]
        household_id = r.json()["user"]["household_id"]
        headers = {"Authorization": f"Bearer {token}"}

        approach = _approach_fixes()
        r = client.post(
            "/api/gate/gps-event",
            json={"fix": approach[-1], "history": approach[:-1], "household_id": household_id},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["should_trigger"] is True
        assert body["action"] == "OPEN_GATE"
        assert body["relay_signal"] == 1
        assert body["distance_m"] < 45.0

        # Gate should be open, event logged with gps_geofence source
        r = client.get("/api/gate/status", headers=headers)
        assert r.status_code == 200
        assert r.json()["gate_status"] == "open"

        r = client.get("/api/logs?source=gps_geofence", headers=headers)
        assert r.status_code == 200
        logs = r.json()
        assert any(log["trigger_source"] == "gps_geofence" and log["decision"] == "opened" for log in logs)

        pass_by = _pass_by_fixes()
        r = client.post(
            "/api/gate/gps-event",
            json={"fix": pass_by[-1], "history": pass_by[:-1], "household_id": household_id},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["should_trigger"] is False
        assert body["action"] == "KEEP_CLOSED"
        assert body["relay_signal"] == 0
