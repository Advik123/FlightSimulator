"""Flat placeholder terrain tests (headless: a ShowBase with no window, no frames rendered)."""
from __future__ import annotations

import numpy as np
import pytest
from panda3d.core import GeomVertexReader

from f22sim.config import DEFAULTS, load_config
from panda3d.core import Vec3

from f22sim.terrain import (
    DEFAULT_FLAT_ELEVATION_M,
    GROUND_CELL_M,
    GROUND_EXTENT_M,
    VIEW_DISTANCE_M,
    FlatTerrain,
    _ground_geom_node,
    create_terrain,
)
from tests.conftest import ROOT


def _config(elevation: float | None = None) -> dict:
    return {} if elevation is None else {"terrain": {"flat_elevation_m": elevation}}


def _triangle_normals(geom_node) -> list[np.ndarray]:
    """Unnormalised winding normals (CCW seen from the front), one per triangle."""
    geom = geom_node.get_geom(0)
    vertex = GeomVertexReader(geom.get_vertex_data(), "vertex")
    prim = geom.get_primitive(0)
    normals = []
    for t in range(prim.get_num_primitives()):
        pts = []
        for k in range(3):
            vertex.set_row(prim.get_vertex(3 * t + k))
            pts.append(np.array(vertex.get_data3(), dtype=float))
        normals.append(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
    return normals


def test_height_at_is_constant_everywhere(panda_base):
    t = FlatTerrain(panda_base, _config(elevation=702.0))
    for x, y in [(0, 0), (-3000, 12), (1.0e4, -4.0e4), (1.0e6, 1.0e6), (-7.5, 2.25)]:
        assert t.height_at(x, y) == 702.0
    assert t.elevation_at_origin == 702.0


def test_flat_elevation_comes_from_config(panda_base):
    t = FlatTerrain(panda_base, _config(elevation=1234.5))
    assert t.height_at(500.0, -800.0) == pytest.approx(1234.5)
    t.node.remove_node()


def test_default_elevation_is_edwards_runway_and_matches_config_toml(panda_base):
    assert DEFAULT_FLAT_ELEVATION_M == pytest.approx(702.0)
    assert DEFAULTS["terrain"]["flat_elevation_m"] == pytest.approx(DEFAULT_FLAT_ELEVATION_M)
    cfg = load_config(ROOT / "config.toml")
    assert cfg["terrain"]["flat_elevation_m"] == pytest.approx(DEFAULT_FLAT_ELEVATION_M)
    t = create_terrain(panda_base, cfg)
    assert t.height_at(0.0, 0.0) == pytest.approx(702.0)
    t.node.remove_node()


def test_create_terrain_has_the_protocol_surface(panda_base):
    t = create_terrain(panda_base, _config(elevation=702.0))
    assert t.view_distance_m == VIEW_DISTANCE_M
    assert t.update((0.0, 0.0, 100.0)) is None
    assert t.node.get_parent() == panda_base.render
    t.node.remove_node()


def test_ground_grid_covers_the_plane_without_gaps():
    node = _ground_geom_node(GROUND_EXTENT_M, GROUND_CELL_M)
    cells = round(GROUND_EXTENT_M / GROUND_CELL_M)
    geom = node.get_geom(0)
    assert geom.get_vertex_data().get_num_rows() == (cells + 1) ** 2
    assert geom.get_primitive(0).get_num_primitives() == 2 * cells * cells
    areas = [0.5 * np.linalg.norm(n) for n in _triangle_normals(node)]
    assert sum(areas) == pytest.approx(GROUND_EXTENT_M ** 2, rel=1e-9)


def test_ground_triangles_face_up():
    node = _ground_geom_node(GROUND_EXTENT_M, GROUND_CELL_M)
    normals = _triangle_normals(node)
    assert all(n[2] > 0.0 for n in normals)


def test_ground_node_is_level_with_extent(panda_base):
    t = FlatTerrain(panda_base, _config(elevation=702.0))
    ground = t.node.find("**/ground")
    assert not ground.is_empty()
    lo, hi = ground.get_tight_bounds(panda_base.render)
    assert lo.x == pytest.approx(-GROUND_EXTENT_M / 2, abs=1e-3)
    assert hi.y == pytest.approx(GROUND_EXTENT_M / 2, abs=1e-3)
    assert lo.z == pytest.approx(702.0, abs=1e-3) and hi.z == pytest.approx(702.0, abs=1e-3)
    assert not ground.get_two_sided()
    t.node.remove_node()


def test_ground_texture_repeats_with_mipmaps_and_anisotropy():
    from panda3d.core import SamplerState

    from f22sim.shaders.material import ground_texture

    tex = ground_texture()
    assert tex.get_x_size() == tex.get_y_size() == 512
    assert tex.get_wrap_u() == SamplerState.WM_repeat and tex.get_wrap_v() == SamplerState.WM_repeat
    assert tex.get_minfilter() == SamplerState.FT_linear_mipmap_linear
    assert tex.get_anisotropic_degree() == 16


def _full_config(elevation: float = 702.0, runway_heading_deg: float = 58.0, runway: bool = True) -> dict:
    return {
        "terrain": {"flat_elevation_m": elevation},
        "location": {
            "runway": runway,
            "runway_heading_deg": runway_heading_deg,
            "runway_length_m": 3000.0,
            "runway_width_m": 60.0,
        },
    }


def test_terrain_builds_ground_and_runway(panda_base):
    t = FlatTerrain(panda_base, _full_config(elevation=702.0))
    names = sorted(child.get_name() for child in t.node.get_children())
    assert names == ["ground", "runway"]
    assert hasattr(t, "runway_node")
    t.node.remove_node()


def test_runway_card_is_coplanar_with_ground_and_faces_up(panda_base):
    t = FlatTerrain(panda_base, _full_config(elevation=702.0, runway_heading_deg=90.0))
    rw = t.runway_node
    assert rw.get_z(panda_base.render) == pytest.approx(702.0, abs=1e-4)
    card = rw.find("**/runway-pavement")
    up = panda_base.render.get_relative_vector(card, Vec3(0, -1, 0))
    assert up.z > 0.99
    assert not card.get_two_sided()
    t.node.remove_node()


def test_runway_heading_follows_config(panda_base):
    t = FlatTerrain(panda_base, _full_config(elevation=702.0, runway_heading_deg=90.0))
    p_end = panda_base.render.get_relative_point(t.runway_node, (0, 500, 0))
    assert p_end[0] == pytest.approx(500.0, abs=1e-3) and p_end[1] == pytest.approx(0.0, abs=1e-3)
    t.node.remove_node()


def test_runway_disabled_has_no_runway_node(panda_base):
    t = FlatTerrain(panda_base, _full_config(elevation=702.0, runway=False))
    assert [c.get_name() for c in t.node.get_children()] == ["ground"]
    assert not hasattr(t, "runway_node")
    t.node.remove_node()


def test_runway_texture_material_exists():
    from f22sim.shaders.material import RUNWAY_PATH, runway_texture

    tex = runway_texture()
    assert tex is not None
    assert RUNWAY_PATH.is_file()
    assert RUNWAY_PATH.stat().st_size > 256
