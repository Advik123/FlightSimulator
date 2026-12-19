"""Runway geometry helpers."""
from __future__ import annotations

import math

import pytest

from f22sim.runway import (
    approach_track_deg,
    downrange_to_threshold_m,
    intercept_track_deg,
    offsets_m,
    on_surface,
)


def test_offsets_on_centerline_at_origin():
    along, across = offsets_m(0.0, 0.0, 90.0)
    assert along == pytest.approx(0.0) and across == pytest.approx(0.0)


def test_offsets_across_positive_to_east_of_north_heading_runway():
    along, across = offsets_m(50.0, 0.0, 0.0)
    assert across == pytest.approx(50.0, abs=0.01)


def test_on_surface_box():
    rw = {"enabled": True, "heading_deg": 90.0, "length_m": 2000.0, "width_m": 40.0}
    assert on_surface(0.0, 0.0, rw)
    assert on_surface(900.0, 15.0, rw)
    assert not on_surface(0.0, 30.0, rw)
    assert not on_surface(1100.0, 0.0, rw)


def test_intercept_turns_left_when_right_of_centerline():
    track = intercept_track_deg(90.0, 100.0, 500.0)
    assert track < 90.0


def test_approach_track_uses_capture_bearing_when_far_off_centreline():
    hdg = 58.0
    track = approach_track_deg(2000.0, 500.0, hdg, 5000.0, 400.0, 2000.0)
    assert abs(((track - hdg + 180.0) % 360.0) - 180.0) > 8.0


def test_downrange_to_threshold_sign():
    length = 3000.0
    assert downrange_to_threshold_m(0.0, length) == pytest.approx(1500.0)
    assert downrange_to_threshold_m(-1500.0, length) == pytest.approx(0.0)
    assert downrange_to_threshold_m(1500.0, length) == pytest.approx(3000.0)