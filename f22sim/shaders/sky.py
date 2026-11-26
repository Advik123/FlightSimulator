"""Gradient sky dome with a sun disc that tracks the directional light."""
from __future__ import annotations

import math
from typing import Any, Mapping

from .material import DEFAULT_FOG, DEFAULT_HORIZON, DEFAULT_ZENITH, SHADER_DIR, fnum, rgb3


def _dome() -> Any:
    from panda3d.core import Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter

    rings, segments = 20, 48
    vdata = GeomVertexData("sky", GeomVertexFormat.get_v3(), Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    for ring in range(rings + 1):
        phi = ring / rings * math.pi
        z = math.cos(phi)
        radius = math.sin(phi)
        for seg in range(segments):
            theta = seg / segments * math.tau
            vertex.add_data3(math.cos(theta) * radius, math.sin(theta) * radius, z)
    tris = GeomTriangles(Geom.UH_static)
    for ring in range(rings):
        for seg in range(segments):
            i0 = ring * segments + seg
            i1 = ring * segments + (seg + 1) % segments
            i2 = (ring + 1) * segments + seg
            i3 = (ring + 1) * segments + (seg + 1) % segments
            tris.add_vertices(i0, i2, i1)
            tris.add_vertices(i1, i2, i3)
    tris.close_primitive()
    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode("sky-dome")
    node.add_geom(geom)
    return node


def attach_sky(camera: Any, render: Any, view_distance: float, gfx: Mapping[str, Any], sun_direction: tuple[float, float, float]) -> Any:
    """Parent a world-aligned dome to the camera and return its node."""
    from panda3d.core import Filename, Shader, Vec3

    sky = camera.attach_new_node(_dome())
    sky.set_scale(max(view_distance, 500.0) * 0.92)
    sky.set_compass(render)
    sky.set_light_off(1)
    sky.set_fog_off()
    sky.set_two_sided(True)
    sky.set_depth_write(False)
    sky.set_depth_test(False)
    sky.set_bin("background", 0)
    shader = Shader.load(
        Shader.SL_GLSL,
        Filename.from_os_specific(str(SHADER_DIR / "sky.vert.glsl")),
        Filename.from_os_specific(str(SHADER_DIR / "sky.frag.glsl")),
    )
    if shader is None:
        raise RuntimeError("sky shader failed to compile")
    horizon = rgb3(gfx, "horizon_color", DEFAULT_HORIZON)
    zenith = rgb3(gfx, "zenith_color", DEFAULT_ZENITH)
    sky.set_shader(shader)
    sky.set_shader_input("sun_dir", Vec3(*sun_direction))
    sky.set_shader_input("horizon_color", Vec3(*horizon))
    sky.set_shader_input("zenith_color", Vec3(*zenith))
    sky.set_shader_input("fog_color", Vec3(*rgb3(gfx, "fog_color", DEFAULT_FOG)))
    sky.set_shader_input("horizon_haze", fnum(gfx, "horizon_haze", 0.78, 0.0, 1.0))
    return sky
