"""Synthetic GPS trajectories for smart-gate geofence trigger classification.

The web app models ``trigger_source = gps_geofence`` but has no GPS data yet.
This module simulates realistic 1 Hz GPS trips of a vehicle around a private
house gate in Almaty (43.238949, 76.889709):

  * approach  - drives toward the gate and slows down (trigger = 1 near gate)
  * pass_by   - drives past the house on a nearby road (negative, distance can be < 50 m)
  * leave     - starts at the gate and drives away (negative)
  * parked    - parked / creeping 30-110 m from the gate (negative)
  * abort     - approaches then turns away 55-95 m before the gate (negative)

The binary target is ``should_trigger``: the gate controller should wake the
camera / open the gate at this GPS fix.  Features are computed causally from
noisy consumer-grade GPS fixes only (distance, bearing alignment, closing speed,
rolling distance slope, dwell time, accuracy, ...), so the models cannot cheat
with simulator internals.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from common import DATA_DIR, METRICS_DIR, TABLES_DIR, save_json

HOME_LAT = 43.238949
HOME_LON = 76.889709
HOME_NAME = "Smart gate (Almaty)"
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(HOME_LAT))

TRIGGER_RADIUS_M = 45.0
ALL_TYPES = ["approach", "pass_by", "leave", "parked", "abort"]


def wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def local_to_latlon(east_m: float, north_m: float) -> Tuple[float, float]:
    return HOME_LAT + north_m / M_PER_DEG_LAT, HOME_LON + east_m / M_PER_DEG_LON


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


def dir_from_bearing(deg: float) -> Tuple[float, float]:
    rad = math.radians(deg)
    return math.sin(rad), math.cos(rad)  # east, north


def motion_heading(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dn = (lat2 - lat1) * M_PER_DEG_LAT
    de = (lon2 - lon1) * M_PER_DEG_LON
    return (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0


@dataclass
class TrueFix:
    t: float
    east: float
    north: float
    speed_kmh: float
    heading: float
    should_trigger: int = 0


def _step_motion(e: float, n: float, heading_deg: float, speed_kmh: float, dt: float) -> Tuple[float, float]:
    de, dn = dir_from_bearing(heading_deg)
    dist = speed_kmh / 3.6 * dt
    return e + de * dist, n + dn * dist


def simulate_approach(rng: random.Random, trip_id: int) -> List[TrueFix]:
    d0 = rng.uniform(140, 620)
    bearing_from_home = rng.uniform(0, 360)
    de, dn = dir_from_bearing(bearing_from_home)
    e, n = de * d0, dn * d0
    v0 = rng.uniform(32, 58)
    curve_amp = rng.uniform(-16, 16)
    curve_phase = rng.uniform(0, 2 * math.pi)
    fixes: List[TrueFix] = []
    t = 0.0
    dt_base = 1.0
    for step in range(140):
        dist = math.hypot(e, n)
        # smooth deceleration profile
        if dist > 130:
            speed = v0
        else:
            frac = max(0.0, min(1.0, (dist - 6.0) / 124.0))
            speed = 5.0 + (v0 - 5.0) * frac
            speed = max(4.0, speed)
        speed = max(2.5, speed + rng.gauss(0, 0.6))
        dt = dt_base + rng.uniform(-0.12, 0.18)
        # path: toward home + gentle lateral curve that fades near gate
        to_home_bearing = (math.degrees(math.atan2(-e, -n)) + 360.0) % 360.0
        fade = max(0.0, min(1.0, (dist - 35.0) / 160.0))
        heading = to_home_bearing + curve_amp * fade * math.sin(step * 0.14 + curve_phase)
        heading = (heading + rng.gauss(0, 1.0)) % 360.0
        e, n = _step_motion(e, n, heading, speed, dt)
        t += dt
        new_dist = math.hypot(e, n)
        trigger = 1 if (new_dist <= TRIGGER_RADIUS_M and speed <= 30.0) else 0
        fixes.append(TrueFix(t, e, n, speed, heading, trigger))
        if new_dist <= 4.0:
            break
    return fixes


def simulate_pass_by(rng: random.Random, trip_id: int) -> List[TrueFix]:
    # straight road at perpendicular offset b from home
    b = rng.uniform(20, 40) if rng.random() < 0.42 else rng.uniform(55, 140)
    road_angle = rng.uniform(0, 360)
    de, dn = dir_from_bearing(road_angle)  # road direction unit vector
    # perpendicular offset direction
    pe, pn = -dn, de
    start_along = -rng.uniform(220, 520)
    end_along = rng.uniform(220, 560)
    speed = rng.uniform(28, 62)
    pos_along = start_along
    # place point at offset b along perpendicular
    e, n = pe * b + de * pos_along, pn * b + dn * pos_along
    fixes: List[TrueFix] = []
    t = 0.0
    direction_sign = 1
    for _ in range(160):
        dt = 1.0 + rng.uniform(-0.12, 0.15)
        speed_now = max(10.0, speed + rng.gauss(0, 1.2) + 2.0 * math.sin(pos_along * 0.004))
        pos_along += direction_sign * speed_now / 3.6 * dt
        e, n = pe * b + de * pos_along, pn * b + dn * pos_along
        t += dt
        heading = (road_angle if direction_sign > 0 else (road_angle + 180.0)) + rng.gauss(0, 1.5)
        fixes.append(TrueFix(t, e, n, speed_now, heading % 360.0, 0))
        if pos_along >= end_along:
            break
    return fixes


def simulate_leave(rng: random.Random, trip_id: int) -> List[TrueFix]:
    d0 = rng.uniform(3, 18)
    bearing = rng.uniform(0, 360)
    de, dn = dir_from_bearing(bearing)
    e, n = de * d0, dn * d0
    fixes: List[TrueFix] = []
    t = 0.0
    speed = 0.0
    target_speed = rng.uniform(30, 52)
    end_distance = rng.uniform(260, 480)
    for _ in range(120):
        dt = 1.0 + rng.uniform(-0.1, 0.15)
        speed = min(target_speed, speed + rng.uniform(3.0, 7.0) * dt)
        # slight curve when leaving the yard
        heading = (bearing + rng.uniform(-6, 6)) % 360.0
        e, n = _step_motion(e, n, heading, speed, dt)
        t += dt
        fixes.append(TrueFix(t, e, n, speed, heading, 0))
        if math.hypot(e, n) >= end_distance:
            break
    return fixes


def simulate_parked(rng: random.Random, trip_id: int) -> List[TrueFix]:
    b = rng.uniform(28, 45) if rng.random() < 0.45 else rng.uniform(55, 115)
    ang = rng.uniform(0, 360)
    de, dn = dir_from_bearing(ang)
    base_e, base_n = de * b, dn * b
    heading = rng.uniform(0, 360)
    fixes: List[TrueFix] = []
    t = 0.0
    duration = rng.randint(25, 70)
    e, n = base_e, base_n
    for _ in range(duration):
        dt = 1.0 + rng.uniform(-0.1, 0.15)
        creep = rng.uniform(0, 2.2) if rng.random() < 0.25 else rng.uniform(0, 0.4)
        # tiny random drift
        heading = (heading + rng.gauss(0, 9)) % 360.0
        e = base_e + rng.gauss(0, 0.8) + de * creep / 3.6 * dt
        n = base_n + rng.gauss(0, 0.8) + dn * creep / 3.6 * dt
        t += dt
        fixes.append(TrueFix(t, e, n, creep, heading, 0))
    return fixes


def simulate_abort(rng: random.Random, trip_id: int) -> List[TrueFix]:
    d0 = rng.uniform(200, 520)
    bearing_from_home = rng.uniform(0, 360)
    de, dn = dir_from_bearing(bearing_from_home)
    e, n = de * d0, dn * d0
    v0 = rng.uniform(30, 50)
    turn_dist = rng.uniform(58, 105)
    end_distance = rng.uniform(280, 480)
    turned = False
    turn_heading = None
    speed = v0
    fixes: List[TrueFix] = []
    t = 0.0
    for _ in range(130):
        dist = math.hypot(e, n)
        if not turned and dist <= turn_dist:
            turned = True
            to_home = (math.degrees(math.atan2(-e, -n)) + 360.0) % 360.0
            turn_heading = (to_home + rng.choice([-1, 1]) * rng.uniform(70, 110)) % 360.0
            speed = max(10.0, speed * 0.45)
        if not turned:
            speed = v0 if dist > 120 else max(12.0, v0 * (dist / 120.0))
            to_home_bearing = (math.degrees(math.atan2(-e, -n)) + 360.0) % 360.0
            heading = (to_home_bearing + rng.gauss(0, 1.0)) % 360.0
        else:
            speed = min(48.0, speed + rng.uniform(3.0, 6.0) + rng.gauss(0, 0.5))
            heading = (turn_heading + rng.gauss(0, 1.2)) % 360.0
        dt = 1.0 + rng.uniform(-0.1, 0.15)
        e, n = _step_motion(e, n, heading, speed, dt)
        t += dt
        fixes.append(TrueFix(t, e, n, speed, heading, 0))
        if turned and math.hypot(e, n) > end_distance:
            break
    return fixes


GENERATORS = {
    "approach": simulate_approach,
    "pass_by": simulate_pass_by,
    "leave": simulate_leave,
    "parked": simulate_parked,
    "abort": simulate_abort,
}

TRIP_COUNTS = {"approach": 160, "pass_by": 100, "leave": 60, "parked": 50, "abort": 50}


def noisy_fix(rng: random.Random, tf: TrueFix, prev_true: TrueFix | None, prev_lat: float | None, prev_lon: float | None, prev_speed: float | None, prev_t: float | None):
    """Generate a noisy GPS observation for a true fix."""
    accuracy = rng.uniform(2.5, 12.0)
    if rng.random() < 0.04:
        accuracy = rng.uniform(15.0, 30.0)
    sigma = accuracy / 2.0
    lat_true, lon_true = local_to_latlon(tf.east, tf.north)
    dlat = rng.gauss(0, sigma) / M_PER_DEG_LAT
    dlon = rng.gauss(0, sigma) / M_PER_DEG_LON
    lat = lat_true + dlat
    lon = lon_true + dlon
    if rng.random() < 0.015:  # multipath outlier
        lat += rng.uniform(-40, 40) / M_PER_DEG_LAT
        lon += rng.uniform(-40, 40) / M_PER_DEG_LON
    speed_obs = max(0.0, tf.speed_kmh + rng.gauss(0, 1.2) + (rng.gauss(0, 3.0) if tf.speed_kmh < 3 else 0))
    # Heading from device is noisy, especially when stationary
    if tf.speed_kmh < 2.0:
        heading_obs = (tf.heading + rng.gauss(0, 25.0)) % 360.0
    else:
        heading_obs = (tf.heading + rng.gauss(0, 4.0)) % 360.0
    dt = 1.0 if prev_t is None else max(0.2, tf.t - prev_t)
    return lat, lon, accuracy, speed_obs, heading_obs, dt


def build_trip_features(rows: List[Dict]) -> List[Dict]:
    """Compute causal features for each fix inside one trip."""
    out = []
    dist_hist: List[float] = []
    speed_hist: List[float] = []
    align_hist: List[float] = []
    first_dist = rows[0]["distance_m"]
    in_zone_time = 0.0
    stopped_time = 0.0
    min_dist = float("inf")
    prev_dist = None
    prev_speed = None
    prev_dt = 1.0
    for i, r in enumerate(rows):
        d = r["distance_m"]
        speed = r["speed_kmh"]
        heading = r["heading_deg"]
        bearing = bearing_deg(r["lat"], r["lon"], HOME_LAT, HOME_LON)
        err = wrap180(heading - bearing)
        align = math.cos(math.radians(err))
        cross_track = d * math.sin(math.radians(abs(err)))
        along_track = d * math.cos(math.radians(err))
        dist_hist.append(d)
        speed_hist.append(speed)
        align_hist.append(align)
        dt = r["dt_s"]

        if prev_dist is None:
            closing_ms = 0.0
            closing_kmh = 0.0
            speed_delta = 0.0
            accel = 0.0
        else:
            closing_ms = -(d - prev_dist) / max(dt, 0.2)
            closing_kmh = closing_ms * 3.6
            speed_delta = speed - prev_speed
            accel = speed_delta / 3.6 / max(dt, 0.2)

        window = dist_hist[-5:]
        if len(window) >= 2:
            # slope of distance over the recent window (m/s)
            t_idx = np.arange(len(window), dtype=float)
            slope = float(np.polyfit(t_idx, window, 1)[0])
            win_mean = float(np.mean(window))
            win_std = float(np.std(window))
        else:
            slope = closing_ms * -1
            win_mean = float(np.mean(window))
            win_std = 0.0

        if d <= 60.0:
            in_zone_time += dt
        if speed < 3.0:
            stopped_time += dt
        min_dist = min(min_dist, d)

        row = dict(r)
        row.update(
            {
                "bearing_to_home_deg": round(bearing, 2),
                "heading_error_deg": round(err, 2),
                "heading_alignment": round(align, 4),
                "cross_track_m": round(cross_track, 2),
                "along_track_m": round(along_track, 2),
                "closing_speed_ms": round(closing_ms, 3),
                "closing_speed_kmh": round(closing_kmh, 2),
                "speed_delta_kmh": round(speed_delta, 2),
                "accel_ms2": round(accel, 3),
                "dist_mean_5": round(win_mean, 2),
                "dist_std_5": round(win_std, 2),
                "dist_slope_5_ms": round(slope, 3),
                "speed_mean_5": round(float(np.mean(speed_hist[-5:])), 2),
                "heading_align_mean_5": round(float(np.mean(align_hist[-5:])), 4),
                "min_distance_so_far_m": round(min_dist, 2),
                "distance_drop_total_m": round(first_dist - d, 2),
                "distance_ratio_to_start": round(d / max(first_dist, 1.0), 4),
                "in_zone_time_s": round(in_zone_time, 1),
                "stopped_time_s": round(stopped_time, 1),
            }
        )
        out.append(row)
        prev_dist, prev_speed, prev_dt = d, speed, dt
    return out


def simulate_trips(seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    trip_records = []
    trip_id = 0

    # Build trip list and stratified splits
    specs = []
    for ttype, count in TRIP_COUNTS.items():
        for _ in range(count):
            specs.append(ttype)
    rng.shuffle(specs)

    # per-type split assignment (70/15/15) done after grouping
    split_by_type: Dict[str, List[str]] = {}
    cycle = ["train"] * 14 + ["val"] * 3 + ["test"] * 3
    for ttype in ALL_TYPES:
        n = TRIP_COUNTS[ttype]
        s = [cycle[(i * 7 + 3) % len(cycle)] for i in range(n)]
        # guarantee each split has at least one trip for every type
        s[0] = "train"
        s[min(1, n - 1)] = "val"
        s[min(2, n - 1)] = "test"
        split_by_type[ttype] = s
    type_counter = {t: 0 for t in ALL_TYPES}

    for ttype in specs:
        trip_id += 1
        split = split_by_type[ttype][type_counter[ttype]]
        type_counter[ttype] += 1
        true_fixes = GENERATORS[ttype](rng, trip_id)
        if len(true_fixes) < 3:
            continue
        rows = []
        prev_lat = prev_lon = prev_speed = prev_t = None
        for tf in true_fixes:
            lat, lon, acc, speed_obs, heading_obs, dt = noisy_fix(rng, tf, None, prev_lat, prev_lon, prev_speed, prev_t)
            dist = haversine_m(lat, lon, HOME_LAT, HOME_LON)
            rows.append(
                {
                    "trip_id": f"T{trip_id:04d}",
                    "trip_type": ttype,
                    "split": split,
                    "t_sec": round(tf.t, 1),
                    "dt_s": round(dt, 2),
                    "lat": round(lat, 7),
                    "lon": round(lon, 7),
                    "accuracy_m": round(float(acc), 2),
                    "speed_kmh": round(float(speed_obs), 2),
                    "heading_deg": round(float(heading_obs), 2),
                    "distance_m": round(dist, 2),
                    "should_trigger": int(tf.should_trigger),
                }
            )
            prev_lat, prev_lon, prev_speed, prev_t = lat, lon, speed_obs, tf.t
        feat_rows = build_trip_features(rows)
        trip_records.extend(feat_rows)

    df = pd.DataFrame(trip_records)
    # Add a few deterministic derived columns used for modelling
    df["has_fix_gap"] = (df["dt_s"] > 1.4).astype(int)
    trip_summary = (
        df.groupby(["trip_id", "trip_type", "split"])
        .agg(n_fixes=("t_sec", "count"), duration_s=("t_sec", "max"), n_positive=("should_trigger", "sum"),
             min_distance_m=("distance_m", "min"), max_speed_kmh=("speed_kmh", "max"))
        .reset_index()
    )
    return df, trip_summary


def main() -> None:
    df, trip_summary = simulate_trips(seed=42)
    df.to_csv(DATA_DIR / "gps_dataset.csv", index=False)
    trip_summary.to_csv(TABLES_DIR / "gps_trip_summary.csv", index=False)

    feature_cols = [c for c in df.columns if c not in ("trip_id", "trip_type", "split", "t_sec", "should_trigger")]
    stats = {
        "home": {"name": HOME_NAME, "lat": HOME_LAT, "lon": HOME_LON},
        "trigger_radius_m": TRIGGER_RADIUS_M,
        "n_trips": int(df["trip_id"].nunique()),
        "n_fixes": int(len(df)),
        "n_positive": int(df["should_trigger"].sum()),
        "positive_rate": round(float(df["should_trigger"].mean()), 4),
        "trip_counts": {k: int(v) for k, v in df.groupby("trip_id")["trip_type"].first().value_counts().items()},
        "split_counts": {s: int(df.loc[df["split"] == s, "trip_id"].nunique()) for s in ["train", "val", "test"]},
        "fixes_by_type": {k: int(v) for k, v in df["trip_type"].value_counts().items()},
        "positive_fixes_by_type": {k: int(v) for k, v in df.groupby("trip_type")["should_trigger"].sum().items()},
        "naive_rule_50m": {
            "accuracy": round(float(((df["distance_m"] <= 50) == df["should_trigger"]).mean()), 4),
            "false_positive_rate": round(float(((df["distance_m"] <= 50) & (df["should_trigger"] == 0)).sum() / max((df["should_trigger"] == 0).sum(), 1)), 4),
            "recall": round(float(((df["distance_m"] <= 50) & (df["should_trigger"] == 1)).sum() / max(df["should_trigger"].sum(), 1)), 4),
        },
        "feature_columns": feature_cols,
        "feature_stats": {
            c: {"min": round(float(df[c].min()), 3), "mean": round(float(df[c].mean()), 3), "max": round(float(df[c].max()), 3)}
            for c in feature_cols
        },
    }
    save_json(METRICS_DIR / "gps_dataset_stats.json", stats)
    print(f"GPS dataset generated: {stats['n_trips']} trips, {stats['n_fixes']} fixes, positives={stats['n_positive']} ({stats['positive_rate']*100:.1f}%)")
    print("Trip counts:", stats["trip_counts"])
    print("Naive 50m rule:", stats["naive_rule_50m"])


if __name__ == "__main__":
    main()
