"""Configuration loading for the F-22 simulator.

``load_config`` reads a TOML file (if present) and merges it over
``DEFAULTS``.  The result is a plain nested ``dict`` shared by every module.
"""
from __future__ import annotations

import copy
import logging
import tomllib
from pathlib import Path
from typing import Any

log = logging.getLogger("f22sim.config")

EDWARDS_LAT = 34.906712
EDWARDS_LON = -117.881189

DEFAULTS: dict[str, dict[str, Any]] = {
    "location": {
        "name": "Edwards AFB, CA",
        "origin_lat": EDWARDS_LAT,
        "origin_lon": EDWARDS_LON,
        "dem_path": "data/edwards_dem.tif",
        "runway": True,
        "runway_heading_deg": 58.0,
        "runway_length_m": 5119.0,
        "runway_width_m": 91.44,
    },
    # lat/lon default to the location origin when omitted.
    "start": {
        "alt_msl_m": 1500.0,
        "heading_deg": 210.0,
        "speed_kts": 250.0,
        "on_runway": False,
    },
    "graphics": {
        "width": 1600,
        "height": 900,
        "fullscreen": False,
        "terrain_size_m": 60000.0,
        "view_distance_m": 30000.0,
    },
    "flight": {"jsbsim_model": "f16", "rate_hz": 120},
    "input": {"joystick": True, "mouse_flight": False},
    "model": {"glb_path": "F-22 Model/F22_Raptor_v3.glb"},
}


def _merge(base: dict, override: dict) -> dict:
    """Return a new dict with ``override`` recursively merged over ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _require_number(cfg: dict, section: str, key: str, lo: float, hi: float) -> None:
    value = cfg[section][key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config [{section}] {key} must be a number, got {value!r}")
    if not lo <= value <= hi:
        raise ValueError(f"config [{section}] {key}={value} outside {lo}..{hi}")


def validate_config(cfg: dict) -> dict:
    """Validate ranges at the system boundary; raise ``ValueError`` if bad."""
    _require_number(cfg, "location", "origin_lat", -90.0, 90.0)
    _require_number(cfg, "location", "origin_lon", -180.0, 180.0)
    _require_number(cfg, "start", "lat", -90.0, 90.0)
    _require_number(cfg, "start", "lon", -180.0, 180.0)
    _require_number(cfg, "start", "alt_msl_m", -500.0, 30000.0)
    _require_number(cfg, "start", "heading_deg", -360.0, 720.0)
    _require_number(cfg, "start", "speed_kts", 0.0, 2000.0)
    _require_number(cfg, "graphics", "width", 320, 16384)
    _require_number(cfg, "graphics", "height", 240, 16384)
    _require_number(cfg, "graphics", "terrain_size_m", 1000.0, 1.0e6)
    _require_number(cfg, "graphics", "view_distance_m", 500.0, 1.0e6)
    _require_number(cfg, "flight", "rate_hz", 10, 1000)
    return cfg


def load_config(path: str | Path = "config.toml") -> dict:
    """Load ``path`` merged over defaults.

    A missing file yields the defaults (logged); a malformed file raises
    ``ValueError`` with the file name so the user can fix it.
    """
    user: dict = {}
    p = Path(path)
    if p.is_file():
        try:
            with p.open("rb") as fh:
                user = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid TOML in {p}: {exc}") from exc
    else:
        log.warning("Config file %s not found; using defaults", p)

    cfg = _merge(DEFAULTS, user)
    start = cfg["start"]
    start.setdefault("lat", cfg["location"]["origin_lat"])
    start.setdefault("lon", cfg["location"]["origin_lon"])
    return validate_config(cfg)
