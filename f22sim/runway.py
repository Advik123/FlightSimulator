"""Runway strip geometry for ground-roll physics and the terrain graphic."""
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