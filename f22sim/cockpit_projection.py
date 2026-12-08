"""Project cockpit part bounds through the active camera lens (for tests)."""
from __future__ import annotations

from pathlib import Path

from panda3d.core import NodePath, Point2, Point3


def _corners(lo: Point3, hi: Point3) -> list[Point3]:
    return [
        Point3(lo.x, lo.y, lo.z), Point3(hi.x, lo.y, lo.z),
        Point3(lo.x, hi.y, lo.z), Point3(hi.x, hi.y, lo.z),
        Point3(lo.x, lo.y, hi.z), Point3(hi.x, lo.y, hi.z),
        Point3(lo.x, hi.y, hi.z), Point3(hi.x, hi.y, hi.z),
    ]


def project_bounds(base, part: NodePath, *, margin: float = 0.0) -> tuple[float, float, float, float] | None:
    """Return ``(min_x, min_y, max_x, max_y)`` in normalized 0..1 screen space.

    All eight corners must project successfully; any failure means off-screen.
    """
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
            return None
        xs.append((px.x + 1.0) * 0.5)
        ys.append((px.y + 1.0) * 0.5)
    return min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin


def assert_aspect2d_in_corner(
    np_: NodePath, *, min_x: float, min_y: float, label: str = "overlay",
) -> None:
    """``aspect2d`` position must sit in the upper-right quadrant."""
    x, _, z = np_.get_pos()
    if x < min_x or z < min_y:
        raise AssertionError(f"{label} not in corner: pos=({x}, {z}), need x>={min_x} z>={min_y}")


def assert_parts_in_view(base, parts: dict[str, NodePath], *, margin: float = 0.02) -> None:
    """Raise ``AssertionError`` if any required part projects outside the viewport."""
    missing = []
    off = []
    for name, np_ in parts.items():
        if name == "minimap_overlay":
            try:
                assert_aspect2d_in_corner(np_, min_x=0.88, min_y=0.72, label=name)
            except AssertionError as exc:
                off.append((name, str(exc)))
            continue
        b = project_bounds(base, np_, margin=0.0)
        if b is None:
            missing.append(name)
            continue
        x0, y0, x1, y1 = b
        if x0 < -margin or y0 < -margin or x1 > 1.0 + margin or y1 > 1.0 + margin:
            off.append((name, b))
    if missing or off:
        raise AssertionError(f"missing projection: {missing}; off-screen: {off}")


def assert_mfd_pixels_not_occluded(base, cockpit, *, out_dir: str = "screenshots") -> None:
    """Sample rendered frame pixels at MFD centers; must show live ADI/radar colour."""
    from panda3d.core import Filename, PNMImage

    from f22sim.cockpit import save_screenshot

    path = save_screenshot(base, out_dir)
    if not path:
        raise AssertionError("screenshot for pixel test failed")
    pnm = PNMImage()
    if not pnm.read(Filename.from_os_specific(path)):
        raise AssertionError(f"could not read {path}")
    w, h = pnm.get_x_size(), pnm.get_y_size()
    panel_gray = (15, 16, 18)
    checks: list[tuple[str, str]] = [
        ("mfd_l", "blue_adi"),
        ("mfd_c", "green_radar"),
        ("mfd_r", "stores_line"),
    ]
    failures = []
    for part_name, kind in checks:
        b = project_bounds(base, cockpit.parts[part_name])
        if b is None:
            failures.append(f"{part_name}: no projection")
            continue
        def _sample(fx: float, fy: float) -> tuple[int, int, int]:
            px = int((b[0] * (1 - fx) + b[2] * fx) * w)
            py = int((1.0 - (b[1] * (1 - fy) + b[3] * fy)) * h)
            px = max(2, min(w - 3, px))
            py = max(2, min(h - 3, py))
            rs = gs = bs = 0.0
            n = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    xel = pnm.get_xel(px + dx, py + dy)
                    rs += xel[0]
                    gs += xel[1]
                    bs += xel[2]
                    n += 1
            return (int(rs / n * 255), int(gs / n * 255), int(bs / n * 255))

        max_green = 0
        max_blue = 0
        panel_hits = 0
        samples = 0
        for ix in range(1, 10):
            for iy in range(1, 10):
                fx, fy = ix / 10.0, iy / 10.0
                avg = _sample(fx, fy)
                samples += 1
                max_green = max(max_green, avg[1])
                max_blue = max(max_blue, avg[2])
                if all(abs(avg[i] - panel_gray[i]) < 8 for i in range(3)):
                    panel_hits += 1
        hit = False
        if kind == "blue_adi" and max_blue >= 35:
            hit = True
        elif kind == "green_radar" and max_green >= 28:
            hit = True
        elif kind == "stores_line" and max_green >= 20:
            hit = True
        elif panel_hits >= samples:
            failures.append(f"{part_name}: fully occluded by panel")
            continue
        if not hit:
            failures.append(
                f"{part_name}: MFD content weak (max_green={max_green}, max_blue={max_blue})"
            )
    Path(path).unlink(missing_ok=True)
    if failures:
        raise AssertionError("; ".join(failures))