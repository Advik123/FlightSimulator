"""Flat placeholder terrain: one level ground plane.

This module is the only place that knows the ground is flat. Everything else
uses the ``Terrain`` protocol (``height_at``, ``update``, ``elevation_at_origin``,
``view_distance_m``, ``node``) and gets an instance from ``create_terrain``, so a
real terrain can replace ``FlatTerrain`` without touching the app, flight model,
or camera.

Coordinates: +X east, +Y north, +Z up, metres MSL (see ``geo.LocalFrame``).
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol

from panda3d.core import NodePath

DEFAULT_FLAT_ELEVATION_M = 702.0  # Edwards AFB runway 04R, about 2,302 ft MSL
GROUND_EXTENT_M = 80_000.0  # edge length of the ground plane, centred on the origin
GROUND_CELL_M = 1_000.0  # plane is split into cells so fixed-function fog varies smoothly
GROUND_TILE_M = 32.0  # metres per repeat of the ground texture
VIEW_DISTANCE_M = 50_000.0  # far clip and fog reference; the plane edge is 40 km out


class Terrain(Protocol):
    """Ground the sim can query and draw. Keep this interface small."""

    elevation_at_origin: float
    view_distance_m: float
    node: NodePath

    def height_at(self, x_m: float, y_m: float) -> float:
        """Ground elevation in MSL metres at a local point."""

    def update(self, camera_pos: Any) -> None:
        """Per-frame hook for terrain that changes detail with the camera."""


def _ground_geom_node(extent_m: float, cell_m: float) -> Any:
    """Upward-facing square of ``extent_m`` split into ``cell_m`` quads, UVs in ``GROUND_TILE_M`` repeats."""
    from panda3d.core import Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter

    cells = max(1, round(extent_m / cell_m))
    step = extent_m / cells
    half = extent_m / 2.0
    n = cells + 1
    vdata = GeomVertexData("ground", GeomVertexFormat.get_v3n3t2(), Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    texcoord = GeomVertexWriter(vdata, "texcoord")
    for j in range(n):
        y = -half + j * step
        for i in range(n):
            x = -half + i * step
            vertex.add_data3(x, y, 0.0)
            normal.add_data3(0.0, 0.0, 1.0)
            texcoord.add_data2(x / GROUND_TILE_M, y / GROUND_TILE_M)
    tris = GeomTriangles(Geom.UH_static)
    for j in range(cells):
        for i in range(cells):
            a = j * n + i
            b, c, d = a + 1, a + n, a + n + 1
            tris.add_vertices(a, b, d)
            tris.add_vertices(a, d, c)
    tris.close_primitive()
    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode("ground")
    node.add_geom(geom)
    return node


class FlatTerrain:
    """Level ground at ``[terrain] flat_elevation_m``."""

    def __init__(self, base: Any, config: Mapping[str, Any]) -> None:
        terrain_cfg = config.get("terrain", {}) or {}
        self.elevation_at_origin = float(terrain_cfg.get("flat_elevation_m", DEFAULT_FLAT_ELEVATION_M))
        self.view_distance_m = VIEW_DISTANCE_M
        self.node = base.render.attach_new_node("terrain")
        self._build_ground()

    def height_at(self, x_m: float, y_m: float) -> float:
        return self.elevation_at_origin

    def update(self, camera_pos: Any) -> None:
        return None

    def _build_ground(self) -> None:
        from .shaders.material import ground_texture

        ground = self.node.attach_new_node(_ground_geom_node(GROUND_EXTENT_M, GROUND_CELL_M))
        ground.set_pos(0.0, 0.0, self.elevation_at_origin)
        ground.set_texture(ground_texture())


def create_terrain(base: Any, config: Mapping[str, Any]) -> Terrain:
    """Build the terrain the sim should use. The rest of the sim only sees ``Terrain``."""
    return FlatTerrain(base, config)
