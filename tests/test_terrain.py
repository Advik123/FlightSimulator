"""Terrain tests (headless; the Panda3D tests use an offscreen window)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from f22sim.geo import LocalFrame
from f22sim.terrain import RUNWAY_LIFT_M
from f22sim.terrain import Heightfield, Terrain, elevation_colors, load_heightfield

ROOT = Path(__file__).resolve().parent.parent
ORIGIN = (36.236, -115.034)


def _fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_dem_under_test", ROOT / "data" / "fetch_dem.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def frame() -> LocalFrame:
    return LocalFrame(*ORIGIN)


@pytest.fixture(scope="module")
def tilted_dem(tmp_path_factory) -> tuple[Path, tuple]:
    """GeoTIFF whose elevation is a plane + bump: bilinear sampling of it is exact."""
    mod = _fetch_module()
    bbox = mod.bbox_for(*ORIGIN, 20.0)
    h, w = mod.grid_shape(bbox, 100.0)
    rows, cols = np.mgrid[0:h, 0:w]
    data = (500.0 + 0.5 * cols + 0.25 * (h - 1 - rows)).astype(np.float32)  # rises east and north
    path = tmp_path_factory.mktemp("dem") / "plane.tif"
    mod._write_geotiff(path, data, bbox)
    return path, bbox


def test_heightfield_matches_grid_samples_and_interpolates():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    hf = Heightfield(data, x0=-10.0, y0=-20.0, sx=5.0, sy=10.0)
    for j in range(3):
        for i in range(4):
            assert hf.height_at(-10 + 5 * i, -20 + 10 * j) == pytest.approx(data[j, i])
    assert hf.height_at(-7.5, -20.0) == pytest.approx((0 + 1) / 2)
    assert hf.height_at(-10.0, -15.0) == pytest.approx((0 + 4) / 2)
    assert hf.height_at(-7.5, -15.0) == pytest.approx((0 + 1 + 4 + 5) / 4)


def test_heightfield_clamps_outside_to_edge_values():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    hf = Heightfield(data, 0.0, 0.0, 1.0, 1.0)
    assert hf.height_at(-1e6, -1e6) == data[0, 0]
    assert hf.height_at(1e6, 1e6) == data[-1, -1]
    assert hf.height_at(1e6, 1.0) == data[1, -1]
    assert hf.height_at(1.0, -50.0) == data[0, 1]


def test_heightfield_vectorised_equals_scalar():
    rng = np.random.default_rng(1)
    hf = Heightfield(rng.uniform(0, 3000, (40, 50)), -100.0, -80.0, 7.0, 9.0)
    xs, ys = rng.uniform(-300, 400, 200), rng.uniform(-300, 400, 200)
    vec = hf.sample(xs, ys)
    for x, y, v in zip(xs, ys, vec):
        assert hf.height_at(x, y) == pytest.approx(float(v), abs=1e-3)


def test_heightfield_rejects_bad_input():
    with pytest.raises(ValueError):
        Heightfield(np.zeros((1, 5)), 0, 0, 1, 1)
    with pytest.raises(ValueError):
        Heightfield(np.full((3, 3), np.nan), 0, 0, 1, 1)
    with pytest.raises(ValueError):
        Heightfield(np.zeros((3, 3)), 0, 0, 0, 1)


def test_loaded_dem_height_at_matches_ground_truth(tilted_dem, frame):
    path, bbox = tilted_dem
    hf = load_heightfield(path, frame)
    west, south, east, north = bbox
    h, w = hf.ny, hf.nx
    dlon, dlat = (east - west) / w, (north - south) / h
    rng = np.random.default_rng(3)
    for _ in range(50):
        lat = rng.uniform(south + 2 * dlat, north - 2 * dlat)
        lon = rng.uniform(west + 2 * dlon, east - 2 * dlon)
        col = (lon - west) / dlon - 0.5
        rowf = (north - lat) / dlat - 0.5  # fractional row from the top
        truth = 500.0 + 0.5 * col + 0.25 * (h - 1 - rowf)
        x, y = frame.to_local(lat, lon)
        assert hf.height_at(x, y) == pytest.approx(truth, abs=0.05)


def test_loaded_dem_is_north_up_oriented(tilted_dem, frame):
    hf = load_heightfield(tilted_dem[0], frame)
    assert hf.height_at(5000, 0) > hf.height_at(-5000, 0)  # east is higher
    assert hf.height_at(0, 5000) > hf.height_at(0, -5000)  # north is higher


def test_real_sample_dem_if_present(frame):
    for name in ("edwards_dem.tif", "sample_dem.tif"):
        path = ROOT / "data" / name
        if path.exists():
            break
    else:
        pytest.skip("repo DEM (edwards_dem.tif or sample_dem.tif) not present")
    hf = load_heightfield(path, frame)
    assert 0 < hf.height_at(0, 0) < 4000
    assert hf.nx > 100 and hf.ny > 100
    assert hf.height_at(1e7, 1e7) == pytest.approx(float(hf.data[-1, -1]))


def test_runway_flattened_and_original_untouched():
    mod = _fetch_module()
    bbox = mod.bbox_for(*ORIGIN, 20.0)
    frame = LocalFrame(*ORIGIN)
    data = mod.procedural_dem(bbox, 60.0, runway_heading_deg=0.0)
    from f22sim.terrain import _heightfield_from_geographic

    raw = _heightfield_from_geographic(np.where(np.arange(data.shape[0])[:, None] >= 0, data + 30 * np.sin(
        np.arange(data.shape[1]) / 3.0)[None, :], data), bbox, frame)
    flat = raw.with_runway(90.0, 2000.0, 60.0)
    e0 = flat.height_at(0, 0)
    assert all(flat.height_at(x, 0) == pytest.approx(e0, abs=1e-3) for x in (-900, -300, 400, 900))
    assert raw.height_at(500, 0) != flat.height_at(500, 0)  # copy, original unchanged
    assert flat.height_at(8000, 8000) == pytest.approx(raw.height_at(8000, 8000))


def test_elevation_colors_range_and_snow():
    h = np.array([[300.0, 900.0, 1800.0], [2400.0, 3200.0, 4000.0]], dtype=np.float32)
    rgb = elevation_colors(h, 30.0, 30.0)
    assert rgb.shape == (2, 3, 3) and rgb.min() >= 0 and rgb.max() <= 1
    assert rgb[1, 2].mean() > rgb[0, 0].mean()  # snow brighter than desert


def test_fetch_helpers():
    mod = _fetch_module()
    w, s, e, n = mod.bbox_for(36.0, -115.0, 40.0)
    assert (e - w) * 111_320 * np.cos(np.radians(36.0)) == pytest.approx(40000, rel=0.01)
    assert (n - s) * 111_132 == pytest.approx(40000, rel=0.01)
    h, wd = mod.grid_shape((w, s, e, n), 30.0)
    assert abs(h - 1333) <= 2 and abs(wd - 1333) <= 2
    dem = mod.procedural_dem((w, s, e, n), 30.0, runway_heading_deg=0.0)
    assert dem.dtype == np.float32 and np.isfinite(dem).all()
    c = dem.shape[0] // 2
    assert np.ptp(dem[c - 20:c + 20, c - 2:c + 3]) < 1.0  # flat strip along the runway axis


# --------------------------- Panda3D (offscreen) --------------------------- #
@pytest.fixture(scope="module")
def base():
    from panda3d.core import loadPrcFileData

    loadPrcFileData("", "window-type offscreen\naudio-library-name null\nwin-size 320 200")
    from direct.showbase.ShowBase import ShowBase

    b = ShowBase()
    yield b
    b.destroy()


def _config(dem: str | None, **gfx):
    loc = {"origin_lat": ORIGIN[0], "origin_lon": ORIGIN[1]}
    if dem:
        loc["dem_path"] = dem
    return {"location": loc, "graphics": gfx}


def test_terrain_builds_offscreen_and_renders(base, tilted_dem, frame):
    path, _ = tilted_dem
    t = Terrain(base, _config(str(path), view_distance_m=30000), frame)
    assert t.node.get_parent() == base.render
    assert t.backend == "geomip"
    assert t.elevation_at_origin == pytest.approx(t.height_at(0, 0))
    base.camera.set_pos(0, -3000, t.elevation_at_origin + 800)
    base.camera.look_at(0, 0, t.elevation_at_origin)
    for _ in range(3):
        t.update(base.camera.get_pos())
        base.graphics_engine.render_frame()
    assert t.height_at(1e7, 1e7) == pytest.approx(t.height_at(5e6, 5e6))
    t.node.remove_node()


def test_mesh_vertices_agree_with_height_at(base, tilted_dem, frame):
    t = Terrain(base, _config(str(tilted_dem[0]), terrain_size_m=8000), frame)
    gm = t._geomip
    h_min, h_range = t._geomip_h
    x_start, y_start, step = t._geomip_origin
    for x, y in [(-3000, -3000), (0, 0), (1500, -2000), (2500, 3500)]:
        ix, iy = (x - x_start) / step, (y - y_start) / step
        mesh_h = h_min + gm.get_elevation(round(ix), round(iy)) * h_range
        tol = step * 0.8 + 1.0  # plane slope ~0.006 m/m
        assert mesh_h == pytest.approx(t.height_at(x_start + round(ix) * step, y_start + round(iy) * step), abs=1.0)
    t.node.remove_node()


def test_runway_node_present_and_aligned(base, tilted_dem, frame):
    cfg = _config(str(tilted_dem[0]))
    cfg["location"].update(runway_heading_deg=90.0, runway_length_m=1000.0, runway_width_m=40.0)
    t = Terrain(base, cfg, frame)
    p_end = base.render.get_relative_point(t.runway_node, (0, 500, 0))
    assert p_end[0] == pytest.approx(500.0, abs=1e-3) and p_end[1] == pytest.approx(0.0, abs=1e-3)
    assert p_end[2] == pytest.approx(t.elevation_at_origin + RUNWAY_LIFT_M, abs=1e-2)
    t.node.remove_node()


def test_runway_texture_material_exists():
    from f22sim.shaders.material import RUNWAY_PATH, runway_texture

    tex = runway_texture()
    assert tex is not None
    assert RUNWAY_PATH.is_file()
    assert RUNWAY_PATH.stat().st_size > 256


def test_runway_can_be_disabled(base, tilted_dem, frame):
    cfg = _config(str(tilted_dem[0]))
    cfg["location"]["runway"] = False
    t = Terrain(base, cfg, frame)
    assert not hasattr(t, "runway_node")
    t.node.remove_node()


def test_missing_dem_falls_back_to_procedural(base, frame, tmp_path):
    t = Terrain(base, _config(str(tmp_path / "nope.tif")), frame)
    assert np.isfinite(t.elevation_at_origin)
    along = (300 * np.sin(np.radians(32.0)), 300 * np.cos(np.radians(32.0)))
    assert t.height_at(0, 0) == pytest.approx(t.height_at(*along), abs=0.01)  # level runway
    t.node.remove_node()


def test_shader_backend_constructs(base, tilted_dem, frame):
    t = Terrain(base, _config(str(tilted_dem[0]), terrain_backend="shader"), frame)
    assert t.backend in ("shader", "geomip")
    assert t.surface in ("splat", "imagery", "colormap")
    t.update((0.0, 0.0, 1000.0))
    t.node.remove_node()


def test_surface_splats_without_sidecar_and_drapes_imagery(base, tilted_dem, frame):
    from panda3d.core import Filename, PNMImage

    path = tilted_dem[0]
    side = path.with_name(path.stem + "_imagery.png")
    side.unlink(missing_ok=True)
    plain = Terrain(base, _config(str(path), view_distance_m=20000), frame)
    assert plain.surface == "splat"
    plain.node.remove_node()

    image = PNMImage(8, 8)
    image.fill(0.25, 0.45, 0.2)
    assert image.write(Filename.from_os_specific(str(side)))
    try:
        draped = Terrain(base, _config(str(path), view_distance_m=20000), frame)
        assert draped.surface == "imagery"
        base.camera.set_pos(0, -2000, draped.elevation_at_origin + 600)
        base.camera.look_at(0, 0, draped.elevation_at_origin)
        draped.update(base.camera.get_pos())
        base.graphics_engine.render_frame()
        draped.node.remove_node()
    finally:
        side.unlink(missing_ok=True)


def test_runway_card_is_one_sided_and_hugs_the_carved_strip(base, tilted_dem, frame):
    cfg = _config(str(tilted_dem[0]))
    t = Terrain(base, cfg, frame)
    assert t.runway_node.get_two_sided() is False
    assert t.runway_node.get_z(base.render) - t.elevation_at_origin == pytest.approx(RUNWAY_LIFT_M, abs=1e-3)
    assert RUNWAY_LIFT_M <= 0.05



def test_runway_pad_is_flat_at_runway_elevation():
    n = 601
    xs = np.arange(n, dtype=np.float32) * 10.0 - 3000.0
    field = Heightfield(np.add.outer(0.2 * xs, 0.3 * xs) + 500.0, xs[0], xs[0], 10.0, 10.0)
    flat = field.with_runway(0.0, 2000.0, 60.0, pad_m=200.0)
    elev = flat.height_at(0.0, 0.0)
    for y in (-1190.0, -1000.0, 0.0, 999.0, 1190.0):
        assert flat.height_at(0.0, y) == pytest.approx(elev, abs=1e-3)
    assert flat.height_at(0.0, 1400.0) != pytest.approx(elev, abs=1e-2)


def _geomip_triangles(root) -> int:
    count = 0
    for gn in root.find_all_matches("**/+GeomNode"):
        for gi in range(gn.node().get_num_geoms()):
            geom = gn.node().get_geom(gi)
            for pi in range(geom.get_num_primitives()):
                count += geom.get_primitive(pi).get_num_primitives()
    return count


def test_geomip_refines_near_focal_point(base):
    path = ROOT / "data" / "edwards_dem.tif"
    if not path.exists():
        pytest.skip("repo DEM edwards_dem.tif not present")
    frame = LocalFrame(34.906712, -117.881189)
    t = Terrain(base, _config(str(path)), frame)
    assert t._mesh_np.get_transform().is_identity()
    x0, y0, step = t._geomip_origin
    near = _geomip_triangles_after_focus(t, 0.0, 0.0, x0, y0, step)
    far = _geomip_triangles_after_focus(t, x0, y0, x0, y0, step)
    assert near > 2 * far
    t.node.remove_node()


def _geomip_triangles_after_focus(t, x, y, x0, y0, step) -> int:
    t._geomip.set_focal_point((x - x0) / step, (y - y0) / step)
    t._geomip.update()
    return _geomip_triangles(t._mesh_np)


def test_spawn_at_runway_threshold_sits_on_runway_plane(base, tilted_dem, frame):
    cfg = _config(str(tilted_dem[0]))
    cfg["location"].update(runway_heading_deg=0.0, runway_length_m=2000.0, runway_width_m=200.0)
    t = Terrain(base, cfg, frame)
    for y in (-1000.0, -1040.0, -1100.0):
        assert t.height_at(0.0, y) == pytest.approx(t.elevation_at_origin, abs=1e-3)
    t.node.remove_node()
