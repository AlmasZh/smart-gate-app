"""GPS geofence ML trigger for the smart gate (pure Python inference).

The model is a small MLP trained in ``ml-final/src/gps_models.py`` on synthetic
GPS trips around an Almaty house gate.  Weights are exported to
``backend/app/ml/gps_mlp_model.json`` and evaluated with plain Python so the
backend does not need PyTorch or NumPy at runtime.

Input: a short history of recent GPS fixes (oldest -> newest) plus the current
fix.  Output: probability that the homeowner vehicle is approaching the gate
and should trigger the gate/camera.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "ml" / "gps_mlp_model.json"

FEATURE_COLUMNS = [
    "distance_m",
    "accuracy_m",
    "speed_kmh",
    "heading_alignment",
    "cross_track_m",
    "along_track_m",
    "closing_speed_ms",
    "closing_speed_kmh",
    "speed_delta_kmh",
    "accel_ms2",
    "dist_mean_5",
    "dist_std_5",
    "dist_slope_5_ms",
    "speed_mean_5",
    "heading_align_mean_5",
    "min_distance_so_far_m",
    "distance_drop_total_m",
    "distance_ratio_to_start",
    "in_zone_time_s",
    "stopped_time_s",
    "dt_s",
    "has_fix_gap",
]


def _wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _slope(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    xm = sum(xs) / n
    ym = sum(values) / n
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, values))
    den = sum((x - xm) ** 2 for x in xs)
    return num / den if den else 0.0


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def compute_features(
    current_fix: Dict[str, Any],
    history: Optional[List[Dict[str, Any]]],
    home_lat: float,
    home_lon: float,
) -> Dict[str, float]:
    """Replicate ml-final/src/gps_simulate.py ``build_trip_features`` causally."""
    seq = list(history or []) + [current_fix]
    dist_hist: List[float] = []
    speed_hist: List[float] = []
    align_hist: List[float] = []
    in_zone_time = 0.0
    stopped_time = 0.0
    min_dist = float("inf")
    prev_dist: Optional[float] = None
    prev_speed: Optional[float] = None
    last_row: Dict[str, Any] = {}

    first_fix = seq[0]
    first_dist = haversine_m(float(first_fix["lat"]), float(first_fix["lon"]), home_lat, home_lon)

    for i, fix in enumerate(seq):
        lat = float(fix["lat"])
        lon = float(fix["lon"])
        speed = float(fix.get("speed_kmh", 0.0))
        heading = float(fix.get("heading_deg", 0.0))
        accuracy = float(fix.get("accuracy_m", 8.0))
        dt = max(0.2, float(fix.get("dt_s", 1.0)))

        dist = haversine_m(lat, lon, home_lat, home_lon)
        bearing = bearing_deg(lat, lon, home_lat, home_lon)
        err = _wrap180(heading - bearing)
        rad = math.radians(abs(err))
        align = math.cos(math.radians(err))
        cross_track = dist * math.sin(rad)
        along_track = dist * math.cos(rad)

        dist_hist.append(dist)
        speed_hist.append(speed)
        align_hist.append(align)

        if prev_dist is None:
            closing_ms = 0.0
            speed_delta = 0.0
            accel = 0.0
        else:
            closing_ms = -(dist - prev_dist) / dt
            speed_delta = speed - (prev_speed if prev_speed is not None else speed)
            accel = speed_delta / 3.6 / dt
        closing_kmh = closing_ms * 3.6

        window = dist_hist[-5:]
        if len(window) >= 2:
            slope = _slope(window)
            win_mean = _mean(window)
            win_std = _std(window)
        else:
            slope = -closing_ms
            win_mean = _mean(window)
            win_std = 0.0

        if dist <= 60.0:
            in_zone_time += dt
        if speed < 3.0:
            stopped_time += dt
        min_dist = min(min_dist, dist)

        if i == len(seq) - 1:
            last_row = {
                "distance_m": dist,
                "accuracy_m": accuracy,
                "speed_kmh": speed,
                "heading_alignment": align,
                "cross_track_m": cross_track,
                "along_track_m": along_track,
                "closing_speed_ms": closing_ms,
                "closing_speed_kmh": closing_kmh,
                "speed_delta_kmh": speed_delta,
                "accel_ms2": accel,
                "dist_mean_5": win_mean,
                "dist_std_5": win_std,
                "dist_slope_5_ms": slope,
                "speed_mean_5": _mean(speed_hist[-5:]),
                "heading_align_mean_5": _mean(align_hist[-5:]),
                "min_distance_so_far_m": min_dist,
                "distance_drop_total_m": first_dist - dist,
                "distance_ratio_to_start": dist / max(first_dist, 1.0),
                "in_zone_time_s": in_zone_time,
                "stopped_time_s": stopped_time,
                "dt_s": dt,
                "has_fix_gap": 1.0 if dt > 1.4 else 0.0,
            }
        prev_dist = dist
        prev_speed = speed

    return {k: float(last_row[k]) for k in FEATURE_COLUMNS}


@lru_cache(maxsize=4)
def load_model(path: str | None = None) -> Dict[str, Any]:
    model_path = Path(path) if path else DEFAULT_MODEL_PATH
    with open(model_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _linear(x: Sequence[float], weight: Sequence[Sequence[float]], bias: Sequence[float]) -> List[float]:
    out = []
    for row, b in zip(weight, bias):
        out.append(sum(w * xv for w, xv in zip(row, x)) + b)
    return out


def _relu(v: Sequence[float]) -> List[float]:
    return [x if x > 0.0 else 0.0 for x in v]


def predict_from_features(features: Dict[str, float], model: Optional[Dict[str, Any]] = None) -> Tuple[float, bool]:
    """Return (probability, should_trigger) for computed feature dict."""
    model = model or load_model()
    mean = model["scaler_mean"]
    scale = model["scaler_scale"]
    cols = model["feature_columns"]
    x = [(float(features[c]) - m) / s for c, m, s in zip(cols, mean, scale)]
    sd = model["state_dict"]
    h = _relu(_linear(x, sd["net.0.weight"], sd["net.0.bias"]))
    h = _relu(_linear(h, sd["net.3.weight"], sd["net.3.bias"]))
    logit = _linear(h, sd["net.5.weight"], sd["net.5.bias"])[0]
    prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
    threshold = float(model.get("threshold", 0.5))
    return prob, prob >= threshold


def predict_gps_trigger(
    current_fix: Dict[str, Any],
    history: Optional[List[Dict[str, Any]]],
    home_lat: float,
    home_lon: float,
    model: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    model = model or load_model()
    features = compute_features(current_fix, history, home_lat, home_lon)
    prob, trigger = predict_from_features(features, model)
    return {
        "should_trigger": bool(trigger),
        "trigger_probability": round(float(prob), 6),
        "threshold": float(model.get("threshold", 0.5)),
        "distance_m": round(features["distance_m"], 2),
        "speed_kmh": round(features["speed_kmh"], 2),
        "features": {k: round(v, 4) for k, v in features.items()},
        "model": f"GPS-MLP ({model.get('optimizer')}, lr={model.get('learning_rate')})",
    }
