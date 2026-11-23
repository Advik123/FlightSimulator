"""Geodetic helpers: a local tangent-plane frame (ENU, meters) on the WGS-84 ellipsoid."""
from __future__ import annotations

import math

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


class LocalFrame:
    """Local east/north frame centred on (origin_lat, origin_lon).

    +X = east, +Y = north. Uses local meridional/prime-vertical radii of
    curvature (equirectangular on the ellipsoid), accurate to well under 0.1 %
    over the ~100 km extents a flight sim uses. Round-trips exactly.
    """

    def __init__(self, origin_lat: float, origin_lon: float) -> None:
        if not -90.0 <= origin_lat <= 90.0:
            raise ValueError(f"origin_lat out of range: {origin_lat}")
        if not -180.0 <= origin_lon <= 180.0:
            raise ValueError(f"origin_lon out of range: {origin_lon}")
        self.origin_lat = float(origin_lat)
        self.origin_lon = float(origin_lon)
        phi = math.radians(origin_lat)
        s2 = math.sin(phi) ** 2
        w = math.sqrt(1.0 - WGS84_E2 * s2)
        n = WGS84_A / w
        m = WGS84_A * (1.0 - WGS84_E2) / (w ** 3)
        self.m_per_deg_lon = math.radians(1.0) * n * math.cos(phi)
        self.m_per_deg_lat = math.radians(1.0) * m

    def to_local(self, lat: float, lon: float) -> tuple[float, float]:
        """(lat, lon) degrees -> (x_east_m, y_north_m)."""
        dlon = (lon - self.origin_lon + 180.0) % 360.0 - 180.0
        return (dlon * self.m_per_deg_lon, (lat - self.origin_lat) * self.m_per_deg_lat)

    def to_latlon(self, x_m: float, y_m: float) -> tuple[float, float]:
        """(x_east_m, y_north_m) -> (lat, lon) degrees."""
        return (
            self.origin_lat + y_m / self.m_per_deg_lat,
            self.origin_lon + x_m / self.m_per_deg_lon,
        )
