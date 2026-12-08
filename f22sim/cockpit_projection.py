"""Project cockpit part bounds through the active camera lens (for tests)."""
from __future__ import annotations

from panda3d.core import NodePath, Point2, Point3


def _corners(lo: Point3, hi: Point3) -> list[Point3]:
    return [
        Point3(lo.x, lo.y, lo.z), Point3(hi.x, lo.y, lo.z),
        Point3(lo.x, hi.y, lo.z), Point3(hi.x, hi.y, lo.z),
        Point3(lo.x, lo.y, hi.z), Point3(hi.x, lo.y, hi.z),
        Point3(lo.x, hi.y, hi.z), Point3(hi.x, hi.y, hi.z),
    ]


def project_bounds(base, part: NodePath, *, margin: float = 0.0) -> tuple[float, float, float, float] | None:
    """Return ``(min_x, min_y, max_x, max_y)`` in normalized 0..1 screen space."""
    lo, hi = part.get_tight_bounds()
    if lo is None or hi is None:
        return None
    lens = base.camLens
    cam = base.camera
    render = base.render
    xs: list[float] = []
    ys: list[float] = []
    for local in _corners(lo, hi):
        world = render.get_relative_point(part, local)
        cam_space = cam.get_relative_point(render, world)
        px = Point2()
        if not lens.project(cam_space, px):
            continue
        xs.append((px.x + 1.0) * 0.5)
        ys.append((px.y + 1.0) * 0.5)
    if not xs:
        return None
    return min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin


def parts_on_screen(base, parts: dict[str, NodePath], *, margin: float = 0.02) -> dict[str, tuple[float, float, float, float]]:
    """Project named parts; omit any that do not yield visible corners."""
    out: dict[str, tuple[float, float, float, float]] = {}
    for name, np_ in parts.items():
        if np_.is_empty() or np_.is_hidden():
            continue
        bounds = project_bounds(base, np_, margin=margin)
        if bounds is not None:
            out[name] = bounds
    return out


def assert_parts_in_view(base, parts: dict[str, NodePath], *, margin: float = 0.02) -> None:
    """Raise ``AssertionError`` if any required part projects outside the viewport."""
    missing = []
    off = []
    for name, np_ in parts.items():
        b = project_bounds(base, np_, margin=0.0)
        if b is None:
            missing.append(name)
            continue
        x0, y0, x1, y1 = b
        if x0 < -margin or y0 < -margin or x1 > 1.0 + margin or y1 > 1.0 + margin:
            off.append((name, b))
    if missing or off:
        raise AssertionError(f"missing projection: {missing}; off-screen: {off}")