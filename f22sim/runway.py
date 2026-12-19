"""Runway strip geometry in local metres (flight physics, autoland, terrain)."""
from __future__ import annotations

import math
from typing import Mapping


def load_runway_config(config: dict) -> dict:
    loc = (config or {}).get("location", {}) or {}
    return {
        "enabled": bool(loc.get("runway", True)),
        "heading_deg": float(loc.get("runway_heading_deg", 58.0)),
        "length_m": float(loc.get("runway_length_m", 3000.0)),
        "width_m": float(loc.get("runway_width_m", 60.0)),
    }


def offsets_m(x_m: float, y_m: float, heading_deg: float) -> tuple[float, float]:
    """Along-runway and cross-runway offset from the strip centre (metres)."""
    th = math.radians(heading_deg)
    along = x_m * math.sin(th) + y_m * math.cos(th)
    across = x_m * math.cos(th) - y_m * math.sin(th)
    return along, across


def on_surface(x_m: float, y_m: float, runway: Mapping[str, float | bool]) -> bool:
    if not runway.get("enabled", True):
        return True
    along, across = offsets_m(x_m, y_m, float(runway["heading_deg"]))
    return (
        abs(along) <= 0.5 * float(runway["length_m"])
        and abs(across) <= 0.5 * float(runway["width_m"])
    )


def intercept_track_deg(runway_heading_deg: float, across_m: float, downrange_m: float) -> float:
    """Heading (deg) that reduces cross-track error toward the centreline."""
    lead = max(float(downrange_m), 80.0)
    correction = math.degrees(math.atan2(across_m, lead))
    return (runway_heading_deg - correction) % 360.0


def centerline_point_m(along_m: float, heading_deg: float) -> tuple[float, float]:
    th = math.radians(heading_deg)
    return along_m * math.sin(th), along_m * math.cos(th)


def capture_point_m(heading_deg: float, length_m: float, beyond_approach_end_m: float = 3500.0) -> tuple[float, float]:
    """Point on extended centreline beyond the approach (22L) end."""
    aim_along = 0.5 * length_m + beyond_approach_end_m
    return centerline_point_m(aim_along, heading_deg)


def bearing_to_m(x_from: float, y_from: float, x_to: float, y_to: float) -> float:
    """True heading (deg) from one local point to another (+X east, +Y north)."""
    return (math.degrees(math.atan2(x_to - x_from, y_to - y_from)) + 360.0) % 360.0


def wrap_heading_err(heading_deg: float, target_deg: float) -> float:
    return (target_deg - heading_deg + 180.0) % 360.0 - 180.0


def clamp_heading_near(heading_deg: float, reference_deg: float, max_delta_deg: float) -> float:
    err = wrap_heading_err(heading_deg, reference_deg)
    err = max(-max_delta_deg, min(max_delta_deg, err))
    return (reference_deg + err) % 360.0


def approach_track_deg(
    x_m: float,
    y_m: float,
    runway_heading_deg: float,
    length_m: float,
    across_m: float,
    downrange_m: float,
) -> float:
    """Centreline intercept for final approach."""
    cross = abs(across_m)
    lead = max(downrange_m, 250.0)
    if cross > 120.0:
        lead = min(lead, max(350.0, cross * 1.15))
    hdg = intercept_track_deg(runway_heading_deg, across_m, lead)
    limit = 26.0 if cross > 180.0 else 34.0
    return clamp_heading_near(hdg, runway_heading_deg, limit)


def vector_track_deg(
    x_m: float,
    y_m: float,
    runway_heading_deg: float,
    length_m: float,
    across_m: float,
    downrange_m: float,
    heading_deg: float,
) -> float:
    """Heading to maneuver toward the extended centreline before glideslope capture."""
    hdg = runway_heading_deg
    half = 0.5 * length_m
    along, _ = offsets_m(x_m, y_m, hdg)
    cross = abs(across_m)
    tx, ty = capture_point_m(hdg, length_m)
    dist_cap = math.hypot(tx - x_m, ty - y_m)
    on_axis = -half - 250.0 <= along <= half + 3800.0
    if on_axis and cross < 95.0:
        return (hdg + 180.0) % 360.0
    if on_axis and cross < 320.0:
        return approach_track_deg(x_m, y_m, hdg, length_m, across_m, downrange_m)
    if dist_cap < 3500.0 and cross < 400.0:
        return approach_track_deg(x_m, y_m, hdg, length_m, across_m, downrange_m)
    if not on_axis or cross > 400.0 or dist_cap > 6500.0:
        return bearing_to_m(x_m, y_m, tx, ty)
    hdg_err = abs(wrap_heading_err(heading_deg, hdg))
    if hdg_err > 16.0:
        brg = bearing_to_m(x_m, y_m, tx, ty)
        return clamp_heading_near(brg, hdg, 42.0)
    return approach_track_deg(x_m, y_m, hdg, length_m, across_m, downrange_m)


def downrange_to_threshold_m(along_m: float, length_m: float) -> float:
    """Metres along the centreline remaining to the negative-along threshold (04R end)."""
    return along_m + 0.5 * length_m