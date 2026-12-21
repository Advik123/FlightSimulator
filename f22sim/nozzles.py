"""Vectoring nozzle flaps for the game model.

The F119 nozzle is two-dimensional: an upper and a lower flap move between fixed side walls. In
``F22Raptor_game.glb`` those flaps are welded into the fuselage mesh (``Nozzle_Pitch`` is only the
fixed tail structure beside them), so they are cut out at load time and each is bent about its own
root: root vertices stay put, so no gap opens, and everything aft of the short bend section turns by
the full angle. Both flaps turn together to vector thrust and spread apart to open the exit in
afterburner.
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
SIDEWALL_X_M = (0.19, 1.09)         # side wall planes, which never move
SIDEWALL_TOL_M = 0.015
NOZZLE_CUT_Y_M = -6.45              # triangles entirely aft of this belong to a nozzle
MID_HEIGHT_M = 2.05                 # splits the upper flap from the lower
HINGE_Y_M = -6.52                   # just aft of the foremost cut vertices, so the roots never move
UPPER_HINGE_Z_M = 2.5
LOWER_HINGE_Z_M = 1.6
BEND_LENGTH_M = 0.4
# Nozzle exit centres (|x|, y, z), where the exhaust flame starts.
NOZZLE_EXIT_M = (0.64, -7.55, MID_HEIGHT_M)


class VectoringNozzles:
    """Upper and lower flaps of both game-model nozzles as separately posable geometry."""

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
        width = np.abs(corners[:, :, 0])
        height = corners[:, :, 2]
        aft = (corners[:, :, 1] <= NOZZLE_CUT_Y_M).all(axis=1)
        aft &= (width >= NOZZLE_X_RANGE_M[0]).all(axis=1) & (width <= NOZZLE_X_RANGE_M[1]).all(axis=1)
        for wall_x in SIDEWALL_X_M:
            aft &= ~(np.abs(width - wall_x) < SIDEWALL_TOL_M).all(axis=1)
        upper = height.mean(axis=1) > MID_HEIGHT_M
        side = corners[:, :, 0].mean(axis=1)

        self.nodes: dict[str, NodePath] = {}
        # (geom node, rest points, rest normals, hinge height, sign of the area-opening angle)
        self._rest: list[tuple[GeomNode, np.ndarray, np.ndarray, float, float]] = []
        cut = np.zeros(len(triangles), dtype=bool)
        for side_name, on_side in (("L", side < 0.0), ("R", side > 0.0)):
            for flap, on_flap, hinge_z, opening in (("Upper", upper, UPPER_HINGE_Z_M, -1.0),
                                                    ("Lower", ~upper, LOWER_HINGE_Z_M, 1.0)):
                name = f"Nozzle_{flap}_{side_name}"
                chosen = aft & on_side & on_flap
                if not chosen.any():
                    raise ValueError(f"no triangles found for {name}")
                cut |= chosen
                self._add_nozzle(mesh, name, source, state, triangles[chosen], hinge_z, opening)

        remaining = _triangle_primitive(triangles[~cut])
        geom.clear_primitives()
        geom.add_primitive(remaining)
        self.angle_deg = 0.0
        self.opening_deg = 0.0

    def _add_nozzle(self, mesh: NodePath, name: str, source: GeomVertexData,
                    state, triangles: np.ndarray, hinge_z: float, opening: float) -> None:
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
        self._rest.append((geom_node, _read_column(data, "vertex"), _read_column(data, "normal"),
                           hinge_z, opening))

    def pose(self, angle_deg: float, opening_deg: float = 0.0) -> None:
        """``angle_deg`` positive = trailing edges down; ``opening_deg`` spreads the two flaps."""
        if abs(angle_deg - self.angle_deg) < 1e-3 and abs(opening_deg - self.opening_deg) < 1e-3:
            return
        self.angle_deg, self.opening_deg = float(angle_deg), float(opening_deg)
        for geom_node, points, normals, hinge_z, opening in self._rest:
            weight = np.clip((HINGE_Y_M - points[:, 1]) / BEND_LENGTH_M, 0.0, 1.0)
            theta = math.radians(angle_deg + opening * opening_deg) * weight
            c, s = np.cos(theta), np.sin(theta)
            dy, dz = points[:, 1] - HINGE_Y_M, points[:, 2] - hinge_z
            data = geom_node.modify_geom(0).modify_vertex_data()
            _write_column(data, "vertex", np.column_stack(
                [points[:, 0], HINGE_Y_M + c * dy - s * dz, hinge_z + s * dy + c * dz]))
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
