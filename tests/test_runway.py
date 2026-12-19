"""Runway geometry helpers (physics strip / graphic placement)."""
from __future__ import annotations

import pytest

from f22sim.runway import offsets_m, on_surface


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