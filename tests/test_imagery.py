"""Imagery helper tests. No network."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from f22sim.shaders.material import fnum, imagery_sidecar, rgb3, sun_rays
from f22sim.terrain import geographic_bounds

ROOT = Path(__file__).resolve().parent.parent


def _fetch_dem():
    spec = importlib.util.spec_from_file_location("fetch_dem_imagery_test", ROOT / "data" / "fetch_dem.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _imagery():
    spec = importlib.util.spec_from_file_location("fetch_imagery_under_test", ROOT / "tools" / "fetch_imagery.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_geographic_bounds_match_written_geotiff(tmp_path):
    mod = _fetch_dem()
    bbox = (-115.2, 36.0, -114.9, 36.25)
    path = tmp_path / "bounds.tif"
    mod._write_geotiff(path, __import__("numpy").zeros((6, 8), dtype="float32"), bbox)
    assert geographic_bounds(path) == pytest.approx(bbox, abs=1e-5)


def test_pixel_size_caps_long_side_and_stays_even():
    imagery = _imagery()
    width, height = imagery.pixel_size(-118.43, 34.46, -117.33, 35.36, 3072)
    assert max(width, height) == 3072
    assert width % 2 == 0 and height % 2 == 0
    assert abs(width - height) / 3072 < 0.2
    wide, short = imagery.pixel_size(0.0, 0.0, 2.0, 0.2, 1000)
    assert wide == 1000 and short < wide


def test_output_name_and_sidecar_detection(tmp_path):
    imagery = _imagery()
    dem = tmp_path / "edwards_dem.tif"
    dem.write_bytes(b"not a tiff")
    assert imagery.output_path(dem).name == "edwards_dem_imagery.jpg"
    assert imagery_sidecar(dem) is None
    jpg = tmp_path / "edwards_dem_imagery.jpg"
    jpg.write_bytes(b"\xff\xd8" + b"x" * 80)
    assert imagery_sidecar(dem) == jpg


def test_export_url_uses_dem_bbox():
    imagery = _imagery()
    url = imagery._export_url(imagery.SOURCES[0], (-118.1, 34.5, -117.4, 35.2), (1024, 768))
    assert "USGSNAIPImagery" in url
    assert "4326" in url
    assert "-118.10000000" in url
    assert "35.20000000" in url


def test_redaction_detector_flags_a_flat_disk_only():
    import numpy as np

    looks_redacted = _imagery().looks_redacted
    black = np.zeros((64, 3))
    white = np.ones((64, 3)) * 0.99
    desert = np.clip(0.55 + 0.08 * np.random.default_rng(0).standard_normal((64, 3)), 0.2, 0.9)
    assert looks_redacted(black) and looks_redacted(white)
    assert not looks_redacted(desert)


def test_sun_rays_match_panda_hpr():
    # Measured from NodePath.set_hpr(-35, -50, 0): +Y in render space.
    x, y, z = sun_rays(-35.0, -50.0)
    assert (x, y, z) == pytest.approx((0.36868774, 0.5265407, -0.7660444), abs=1e-5)


def test_graphics_readers_reject_bad_values():
    assert fnum({}, "missing", 1.5, 0.0, 3.0) == 1.5
    assert fnum({"sun_pitch_deg": "nope"}, "sun_pitch_deg", -50.0, -89.0, 89.0) == -50.0
    assert fnum({"detail_strength": 4.0}, "detail_strength", 0.18, 0.0, 1.0) == 0.18
    assert rgb3({}, "fog_color", (0.1, 0.2, 0.3)) == (0.1, 0.2, 0.3)
    assert rgb3({"sun_color": "1.0, 0.9, 0.8"}, "sun_color", (0.0, 0.0, 0.0)) == pytest.approx((1.0, 0.9, 0.8))
    assert rgb3({"sun_color": "red"}, "sun_color", (0.2, 0.3, 0.4)) == (0.2, 0.3, 0.4)
