"""Shared graphics helpers: config readers, sun direction, texture byte order."""
from __future__ import annotations

import numpy as np
import pytest

from f22sim.shaders.material import fnum, rgb3, sun_rays


def test_sun_rays_match_panda_hpr():
    # Measured from NodePath.set_hpr(-35, -50, 0): +Y in render space.
    x, y, z = sun_rays(-35.0, -50.0)
    assert (x, y, z) == pytest.approx((0.36868774, 0.5265407, -0.7660444), abs=1e-5)


def test_graphics_readers_reject_bad_values():
    assert fnum({}, "missing", 1.5, 0.0, 3.0) == 1.5
    assert fnum({"sun_pitch_deg": "nope"}, "sun_pitch_deg", -50.0, -89.0, 89.0) == -50.0
    assert fnum({"fog_start_ratio": 4.0}, "fog_start_ratio", 0.12, 0.0, 1.0) == 0.12
    assert rgb3({}, "fog_color", (0.1, 0.2, 0.3)) == (0.1, 0.2, 0.3)
    assert rgb3({"sun_color": "1.0, 0.9, 0.8"}, "sun_color", (0.0, 0.0, 0.0)) == pytest.approx((1.0, 0.9, 0.8))
    assert rgb3({"sun_color": "red"}, "sun_color", (0.2, 0.3, 0.4)) == (0.2, 0.3, 0.4)


def test_texture_helper_keeps_rgb_colours_on_screen():
    from panda3d.core import SamplerState

    from f22sim.shaders.material import _texture_from_rgb

    px = np.zeros((2, 2, 3), dtype=np.uint8)
    px[..., 0] = 255
    tex = _texture_from_rgb("red-test", px)
    assert bytes(tex.get_ram_image_as("RGB"))[:3] == bytes([255, 0, 0])
    assert tex.get_wrap_u() == SamplerState.WM_clamp
    assert _texture_from_rgb("rep", px, repeat=True).get_wrap_u() == SamplerState.WM_repeat
