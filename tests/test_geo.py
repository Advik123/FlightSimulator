import math

import numpy as np
import pytest

from f22sim.geo import LocalFrame


def test_origin_maps_to_zero():
    f = LocalFrame(36.236, -115.034)
    assert f.to_local(36.236, -115.034) == pytest.approx((0.0, 0.0), abs=1e-9)


@pytest.mark.parametrize("lat,lon", [(36.236, -115.034), (0.0, 0.0), (64.1, -21.9), (-33.9, 151.2)])
def test_round_trip(lat, lon):
    f = LocalFrame(lat, lon)
    for x, y in [(0, 0), (12345.6, -9876.5), (-40000.0, 40000.0)]:
        la, lo = f.to_latlon(x, y)
        assert f.to_local(la, lo) == pytest.approx((x, y), abs=1e-6)


def test_axes_east_north_and_scale():
    f = LocalFrame(36.236, -115.034)
    x, y = f.to_local(36.236 + 0.01, -115.034)
    assert x == pytest.approx(0.0, abs=1e-6) and 1105.0 < y < 1115.0  # ~111 km/deg
    x, y = f.to_local(36.236, -115.034 + 0.01)
    assert y == pytest.approx(0.0, abs=1e-6) and 890.0 < x < 900.0  # cos(36.2) * 111.3 km


def test_distance_matches_haversine():
    f = LocalFrame(36.236, -115.034)
    lat2, lon2 = 36.40, -114.85
    x, y = f.to_local(lat2, lon2)
    p1, p2 = math.radians(36.236), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 + 115.034)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    hav = 2 * 6371008.8 * math.asin(math.sqrt(a))
    assert math.hypot(x, y) == pytest.approx(hav, rel=2e-3)


def test_antimeridian_wraps():
    f = LocalFrame(10.0, 179.9)
    x, _ = f.to_local(10.0, -179.9)
    assert 0 < x < 25000


def test_vectorised():
    f = LocalFrame(36.0, -115.0)
    xs = np.array([0.0, 1000.0, -2000.0])
    ys = np.array([0.0, -500.0, 3000.0])
    la, lo = f.to_latlon(xs, ys)
    bx, by = f.to_local(la, lo)
    assert np.allclose(bx, xs) and np.allclose(by, ys)


@pytest.mark.parametrize("lat,lon", [(91, 0), (-91, 0), (0, 181), (0, -181)])
def test_invalid_origin_rejected(lat, lon):
    with pytest.raises(ValueError):
        LocalFrame(lat, lon)
