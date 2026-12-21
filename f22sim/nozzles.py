"""Tilting exhaust nozzles for the game model.

In ``F22Raptor_game.glb`` the two rectangular nozzles are welded into the fuselage mesh
(``Nozzle_Pitch`` is only the flaps outboard of them and the centre piece). They are cut out at load
time into their own geometry and bent about a lateral hinge: vertices at the root stay put, so no
gap opens against the fuselage, and everything aft of the short bend section turns by the full angle.
"""
from __future__ import annotations

import math

import numpy as np
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexReader,
    GeomVertexRewriter,
    NodePath,
    Thread,
)

GAME_MODEL_NAME = "F22Raptor_game.glb"
FUSELAGE_MESH_PATH = "**/Fuselage/Fuselage_mesh"

# Fuselage-mesh coordinates in metres (+Y forward, +Z up).
NOZZLE_X_RANGE_M = (0.17, 1.11)     # |x| span of each nozzle
NOZZLE_CUT_Y_M = -6.45              # triangles entirely aft of this belong to a nozzle
HINGE_Y_M = -6.52                  # just aft of the foremost cut vertices, so the root never moves
HINGE_Z_M = 2.05                    # nozzle mid-height
BEND_LENGTH_M = 0.4


class VectoringNozzles:
    """The two rectangular nozzles of the game model as separately posable geometry."""

    def __init__(self, aircraft_root: NodePath) -> None:
        mesh = aircraft_root.find(FUSELAGE_MESH_PATH)
        if mesh.is_empty():
            raise ValueError("model has no fuselage mesh to cut nozzles from")
        node = mesh.node()
        geom = node.modify_geom(0)
        state = node.get_geom_state(0)
        source = geom.get_vertex_data()
        points = _read_column(source, "vertex")
        triangles = _read_triangles(geom)

        corners = points[triangles]
        aft = (corners[:, :, 1] <= NOZZLE_CUT_Y_M).all(axis=1)
        width = np.abs(corners[:, :, 0])
        lateral = (width >= NOZZLE_X_RANGE_M[0]).all(axis=1) & (width <= NOZZLE_X_RANGE_M[1]).all(axis=1)
        side = corners[:, :, 0].mean(axis=1)

        self.nodes: dict[str, NodePath] = {}
        self._rest: list[tuple[GeomNode, np.ndarray, np.ndarray]] = []
        cut = np.zeros(len(triangles), dtype=bool)
        for name, on_side in (("Nozzle_Body_L", side < 0.0), ("Nozzle_Body_R", side > 0.0)):
            chosen = aft & lateral & on_side
            if not chosen.any():
                raise ValueError(f"no triangles found for {name}")
            cut |= chosen
            self._add_nozzle(mesh, name, source, state, triangles[chosen])

        remaining = _triangle_primitive(triangles[~cut])
        geom.clear_primitives()
        geom.add_primitive(remaining)
        self.angle_deg = 0.0

    def _add_nozzle(self, mesh: NodePath, name: str, source: GeomVertexData,
                    state, triangles: np.ndarray) -> None:
        rows, local = np.unique(triangles, return_inverse=True)
        data = GeomVertexData(name, source.get_format(), Geom.UH_dynamic)
        data.set_num_rows(len(rows))
        for new_row, old_row in enumerate(rows):
            data.copy_row_from(new_row, source, int(old_row), Thread.get_current_thread())
        geom = Geom(data)
        geom.add_primitive(_triangle_primitive(local.reshape(-1, 3)))
        geom_node = GeomNode(name)
        geom_node.add_geom(geom, state)
        self.nodes[name] = mesh.attach_new_node(geom_node)
        self._rest.append((geom_node, _read_column(data, "vertex"), _read_column(data, "normal")))

    def set_angle(self, angle_deg: float) -> None:
        """Pose both nozzles; positive = trailing edge down (rotation about +X)."""
        if abs(angle_deg - self.angle_deg) < 1e-3:
            return
        self.angle_deg = float(angle_deg)
        for geom_node, points, normals in self._rest:
            weight = np.clip((HINGE_Y_M - points[:, 1]) / BEND_LENGTH_M, 0.0, 1.0)
            theta = math.radians(angle_deg) * weight
            c, s = np.cos(theta), np.sin(theta)
            dy, dz = points[:, 1] - HINGE_Y_M, points[:, 2] - HINGE_Z_M
            data = geom_node.modify_geom(0).modify_vertex_data()
            _write_column(data, "vertex", np.column_stack(
                [points[:, 0], HINGE_Y_M + c * dy - s * dz, HINGE_Z_M + s * dy + c * dz]))
            _write_column(data, "normal", np.column_stack(
                [normals[:, 0], c * normals[:, 1] - s * normals[:, 2], s * normals[:, 1] + c * normals[:, 2]]))


def _read_column(data: GeomVertexData, column: str) -> np.ndarray:
    reader = GeomVertexReader(data, column)
    out = np.empty((data.get_num_rows(), 3))
    for i in range(len(out)):
        v = reader.get_data3()
        out[i] = (v.x, v.y, v.z)
    return out


def _write_column(data: GeomVertexData, column: str, values: np.ndarray) -> None:
    writer = GeomVertexRewriter(data, column)
    for x, y, z in values:
        writer.set_data3(float(x), float(y), float(z))


def _read_triangles(geom: Geom) -> np.ndarray:
    indices: list[int] = []
    for i in range(geom.get_num_primitives()):
        prim = geom.get_primitive(i).decompose()
        indices.extend(prim.get_vertex_list())
    return np.array(indices, dtype=np.int64).reshape(-1, 3)


def _triangle_primitive(triangles: np.ndarray) -> GeomTriangles:
    prim = GeomTriangles(Geom.UH_static)
    for a, b, c in triangles:
        prim.add_vertices(int(a), int(b), int(c))
    prim.close_primitive()
    return prim
