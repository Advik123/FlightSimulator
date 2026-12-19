"""Visual-only effects: speed-driven trailing smoke and afterburner exhaust glow.

Nothing here feeds back into the flight model. Smoke puffs live in world space,
so the trail stays where the jet left it and streaks out as the jet gets faster.
The exhaust glow is parented to the airframe, so it follows attitude and hides
with the airframe in cockpit view.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from panda3d.core import (
    CardMaker,
    ColorBlendAttrib,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    InternalName,
    NodePath,
    OmniBoundingVolume,
    Point3,
    SamplerState,
    Texture,
    TransparencyAttrib,
    Vec3,
)

from f22sim.camera import smoothing_alpha
from f22sim.shaders.material import tileable_noise

SMOKE_LOW_TAS_MPS = 60.0       # ~117 kt: no smoke at or below this true airspeed
SMOKE_FULL_TAS_MPS = 220.0     # ~428 kt: full trail at or above this
SMOKE_MIN_RATE_PER_S = 3.0     # puffs per emitter per second just above the threshold
SMOKE_MAX_RATE_PER_S = 50.0    # puffs per emitter per second at full speed
SMOKE_LIFE_S = (2.0, 4.5)      # puff lifetime, slow to fast
SMOKE_FADE_IN_S = 0.01         # a fresh puff reaches full opacity this quickly, so it is visible right behind the jet
SMOKE_SIZE_START_M = (1.6, 2.4)
SMOKE_SIZE_END_M = (3.0, 7.0)
SMOKE_STREAK_M = 60.0          # how far a puff streaks back along the flight path at full speed
SMOKE_TAIL_ALPHA = 0.25        # opacity of the trailing end of a streak, relative to its leading end
SMOKE_PEAK_ALPHA = 0.8
SMOKE_COLOR = (0.94, 0.94, 0.92)
# Full-speed emission keeps about rate * life * emitters = 675 puffs alive; the pool must exceed that or the
# last emitter (the tail) is starved while the wing tips take every free slot.
SMOKE_MAX_PUFFS = 1024
SMOKE_JITTER_M = 0.5
SMOKE_DRAG_PER_S = 0.8
SMOKE_DRIFT_MPS = 0.4
DIRECTION_TAU_S = 0.1
TELEPORT_M = 200.0             # a jump this large in one frame is a reset, not flight
# The runway strip is in the "fixed" bin at draw order 30 and writes depth. These layers
# do not write depth, so they must draw after it or the strip paints over them.
EFFECTS_BIN = "fixed"
SMOKE_DRAW_ORDER = 35
GLOW_DRAW_ORDER = 36

# Smoke shedding points in aircraft coordinates: both wing tips and the tail, above the nozzle flap.
SMOKE_EMITTERS_M = ((6.5, -4.4, 2.0), (-6.5, -4.4, 2.0), (0.0, -9.0, 3.2))

NOZZLE_OFFSET_X_M = 0.85
NOZZLE_AFT_Y_M = -8.9
NOZZLE_HEIGHT_M = 2.05
PLUME_LENGTH_M = 8.0
PLUME_R0_M = 0.55
PLUME_R1_M = 1.7
CORE_LENGTH_M = 5.0
CORE_R0_M = 0.35
CORE_R1_M = 0.9
GLOW_SPRITE_SIZE_M = 2.2

AB_TAU_UP_S = 0.20
AB_TAU_DOWN_S = 0.35
AB_PLUME_ALPHA = 0.6
AB_SPRITE_ALPHA = 0.6

_STREAK_UV = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
_QUAD_TRIS = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
_ROW = 9  # floats per vertex: position (3), RGBA colour (4), texcoord (2)


def speed_factor(tas_mps: float) -> float:
    """Smoothstep from 0 at ``SMOKE_LOW_TAS_MPS`` to 1 at ``SMOKE_FULL_TAS_MPS``."""
    if not math.isfinite(tas_mps):
        return 0.0
    t = max(0.0, min(1.0, (tas_mps - SMOKE_LOW_TAS_MPS) / (SMOKE_FULL_TAS_MPS - SMOKE_LOW_TAS_MPS)))
    return t * t * (3.0 - 2.0 * t)


def _lerp(pair: tuple[float, float], s: float) -> float:
    return pair[0] + (pair[1] - pair[0]) * s


def _vertex_format() -> GeomVertexFormat:
    arr = GeomVertexArrayFormat()
    arr.add_column(InternalName.get_vertex(), 3, Geom.NT_float32, Geom.C_point)
    arr.add_column(InternalName.get_color(), 4, Geom.NT_float32, Geom.C_color)
    arr.add_column(InternalName.get_texcoord(), 2, Geom.NT_float32, Geom.C_texcoord)
    fmt = GeomVertexFormat()
    fmt.add_array(arr)
    return GeomVertexFormat.register_format(fmt)


_FORMAT = _vertex_format()


def _triangle_geom(name: str, rows: np.ndarray, tris: np.ndarray, usage=Geom.UH_static) -> GeomNode:
    """Build a GeomNode from (N, 9) float32 vertex rows and (T, 3) triangle indices."""
    vdata = GeomVertexData(name, _FORMAT, usage)
    vdata.set_num_rows(rows.shape[0])
    vdata.modify_array(0).modify_handle().set_data(np.ascontiguousarray(rows, np.float32).tobytes())
    prim = GeomTriangles(usage)
    for a, b, c in np.asarray(tris, dtype=np.int64):
        prim.add_vertices(int(a), int(b), int(c))
    prim.close_primitive()
    geom = Geom(vdata)
    geom.add_primitive(prim)
    node = GeomNode(name)
    node.add_geom(geom)
    return node


def _cone_geom(name: str, r0: float, r1: float, length: float,
               near_rgba: tuple, far_rgba: tuple, segments: int = 16) -> GeomNode:
    """Open cone from the origin (radius ``r0``) aft along -Y to radius ``r1`` at ``-length``.

    The near ring keeps ``near_rgba``; the far ring fades to ``far_rgba``, so the
    plume is bright at the nozzle and dissolves downstream.
    """
    rows = []
    for ring_y, radius, rgba, v in ((0.0, r0, near_rgba, 0.0), (-length, r1, far_rgba, 1.0)):
        for seg in range(segments):
            ang = seg / segments * math.tau
            rows.append([math.cos(ang) * radius, ring_y, math.sin(ang) * radius, *rgba, seg / segments, v])
    tris = []
    for seg in range(segments):
        nxt = (seg + 1) % segments
        tris.append((seg, segments + seg, nxt))
        tris.append((nxt, segments + seg, segments + nxt))
    return _triangle_geom(name, np.asarray(rows, np.float32), np.asarray(tris))


def _radial_texture(size: int, falloff, inner_rgb, outer_rgb, seed: int, noise: float = 0.0) -> Texture:
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    r = np.clip(np.sqrt(x * x + y * y), 0.0, 1.0)
    alpha = falloff(r).astype(np.float32)
    if noise > 0.0:
        alpha = alpha * (1.0 - noise + noise * tileable_noise(size, 4, seed))
    t = r[..., None]
    rgb = np.asarray(inner_rgb, np.float32) * (1.0 - t) + np.asarray(outer_rgb, np.float32) * t
    data = np.clip(np.concatenate([rgb, alpha[..., None]], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    tex = Texture(f"effects-radial-{seed}")
    tex.setup_2d_texture(size, size, Texture.T_unsigned_byte, Texture.F_rgba8)
    tex.set_ram_image(np.ascontiguousarray(data).tobytes())
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    return tex


def _streak_texture(size: int = 64, seed: int = 7) -> Texture:
    """Soft across the streak's width, uniform along its length (the tail fade is per-vertex)."""
    across = np.linspace(0.0, 1.0, size, dtype=np.float32)
    profile = np.clip(1.0 - np.abs(2.0 * across - 1.0), 0.0, 1.0) ** 1.5
    alpha = np.tile(profile[None, :], (size, 1)) * (0.8 + 0.2 * tileable_noise(size, 4, seed))
    data = np.clip(np.stack([np.ones_like(alpha)] * 3 + [alpha], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    tex = Texture(f"effects-streak-{seed}")
    tex.setup_2d_texture(size, size, Texture.T_unsigned_byte, Texture.F_rgba8)
    tex.set_ram_image(np.ascontiguousarray(data).tobytes())
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    return tex


def _puff_texture() -> Texture:
    """Round soft blob for the puff head: faces the camera, so it stays visible when the streak is seen end-on."""
    return _radial_texture(64, lambda r: np.clip(1.0 - r, 0.0, 1.0) ** 1.5,
                           (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), seed=3, noise=0.2)


def _glow_texture() -> Texture:
    return _radial_texture(64, lambda r: np.exp(-(r * 3.4) ** 2) * np.clip(1.0 - r, 0.0, 1.0) ** 0.4,
                           (1.0, 0.95, 0.80), (1.0, 0.45, 0.12), seed=11)


def _additive_blend() -> ColorBlendAttrib:
    return ColorBlendAttrib.make(ColorBlendAttrib.M_add, ColorBlendAttrib.O_incoming_alpha, ColorBlendAttrib.O_one)


class SmokeTrail:
    """Stretched, camera-facing smoke puffs shed from the wing tips.

    Emission rate, puff size, lifetime, streak length and opacity all scale with
    ``speed_factor``: no trail at taxi or low speed, a long dense streaked trail
    at high speed. Puffs are spawned along the emitter's path between frames so
    the trail stays continuous at high speed.
    """

    def __init__(self, parent: NodePath, emitter_count: int = len(SMOKE_EMITTERS_M)) -> None:
        self.node = parent.attach_new_node("SmokeTrail")
        self.node.set_transparency(TransparencyAttrib.M_alpha)
        self.node.set_depth_write(False)
        self.node.set_two_sided(True)
        self.node.set_light_off(1)
        self.node.set_shader_off(1)
        self.node.set_bin(EFFECTS_BIN, SMOKE_DRAW_ORDER)
        n = SMOKE_MAX_PUFFS
        self._pos = np.zeros((n, 3), np.float32)
        self._vel = np.zeros((n, 3), np.float32)
        self._age = np.zeros(n, np.float32)
        self._life = np.zeros(n, np.float32)
        self._size0 = np.zeros(n, np.float32)
        self._size1 = np.zeros(n, np.float32)
        self._streak = np.zeros(n, np.float32)
        self._peak = np.zeros(n, np.float32)
        self._acc = np.zeros(emitter_count, np.float64)
        self._prev_emitters: Optional[np.ndarray] = None
        self._rng = np.random.default_rng(1)
        self._rows = np.zeros((n, 4, _ROW), np.float32)
        self._head_rows = np.zeros((n, 4, _ROW), np.float32)
        tris = (np.arange(n, dtype=np.int64)[:, None, None] * 4 + _QUAD_TRIS[None, :, :]).reshape(-1, 3)
        geom_node = _triangle_geom("smoke-puffs", self._rows.reshape(-1, _ROW), tris, usage=Geom.UH_dynamic)
        # Puffs move every frame, so the bounds of the initial buffer would be stale; never cull the trail.
        geom_node.set_bounds(OmniBoundingVolume())
        self._vdata = geom_node.modify_geom(0).modify_vertex_data()
        self.node.attach_new_node(geom_node).set_texture(_streak_texture())
        head_node = _triangle_geom("smoke-heads", self._head_rows.reshape(-1, _ROW), tris, usage=Geom.UH_dynamic)
        head_node.set_bounds(OmniBoundingVolume())
        self._head_vdata = head_node.modify_geom(0).modify_vertex_data()
        self.node.attach_new_node(head_node).set_texture(_puff_texture())
        self.live_count = 0

    def reset(self) -> None:
        self._life[:] = 0.0
        self._age[:] = 0.0
        self._acc[:] = 0.0
        self._prev_emitters = None
        self.live_count = 0
        self._rows[:] = 0.0
        self._head_rows[:] = 0.0
        self._write(self._rows.reshape(-1, _ROW))
        self._write(self._head_rows.reshape(-1, _ROW), self._head_vdata)

    def update(self, dt: float, emitters: np.ndarray, speed_mps: float, cam_pos: Sequence[float],
               flight_dir: Sequence[float], emitting: bool = True) -> None:
        emitters = np.asarray(emitters, dtype=np.float32).reshape(-1, 3)
        if self._prev_emitters is None or self._prev_emitters.shape != emitters.shape:
            self._prev_emitters = emitters.copy()
        s = speed_factor(speed_mps)
        dt = max(0.0, float(dt))
        if dt > 0.0:
            self._age += dt
            live = self._age < self._life
            self._pos[live] += self._vel[live] * dt
            self._vel[live] *= math.exp(-SMOKE_DRAG_PER_S * dt)
            if emitting and s > 0.0:
                self._spawn(dt, s, emitters)
        self._prev_emitters = emitters.copy()
        self._draw(np.asarray(cam_pos, dtype=np.float32), np.asarray(flight_dir, dtype=np.float32))

    def _spawn(self, dt: float, s: float, emitters: np.ndarray) -> None:
        rate = _lerp((SMOKE_MIN_RATE_PER_S, SMOKE_MAX_RATE_PER_S), s)
        life = _lerp(SMOKE_LIFE_S, s)
        size0 = _lerp(SMOKE_SIZE_START_M, s)
        size1 = _lerp(SMOKE_SIZE_END_M, s)
        for e in range(emitters.shape[0]):
            self._acc[e] += rate * dt
            n = int(self._acc[e])
            self._acc[e] -= n
            if n <= 0:
                continue
            free = np.flatnonzero(self._age >= self._life)
            n = min(n, free.size)
            if n == 0:
                break
            idx = free[:n]
            u = ((np.arange(n) + 0.5) / n).astype(np.float32)[:, None]
            prev = self._prev_emitters[e]
            base = prev + (emitters[e] - prev) * u
            self._pos[idx] = base + self._rng.normal(0.0, SMOKE_JITTER_M, (n, 3)).astype(np.float32)
            vel = self._rng.normal(0.0, SMOKE_DRIFT_MPS, (n, 3)).astype(np.float32)
            vel[:, 2] = np.abs(vel[:, 2]) * 0.5
            self._vel[idx] = vel
            self._age[idx] = 0.0
            self._life[idx] = life * self._rng.uniform(0.8, 1.2, n)
            self._size0[idx] = size0 * self._rng.uniform(0.8, 1.2, n)
            self._size1[idx] = size1 * self._rng.uniform(0.8, 1.2, n)
            self._streak[idx] = SMOKE_STREAK_M * s
            self._peak[idx] = SMOKE_PEAK_ALPHA * s * self._rng.uniform(0.7, 1.0, n)

    def _draw(self, cam: np.ndarray, flight_dir: np.ndarray) -> None:
        idx = np.flatnonzero(self._age < self._life)
        self.live_count = int(idx.size)
        rows = self._rows
        heads = self._head_rows
        rows[:] = 0.0
        heads[:] = 0.0
        if idx.size:
            t = np.clip(self._age[idx] / self._life[idx], 0.0, 1.0)
            width = self._size0[idx] + (self._size1[idx] - self._size0[idx]) * t
            alpha = self._peak[idx] * np.minimum(1.0, self._age[idx] / SMOKE_FADE_IN_S) * (1.0 - t)
            d = flight_dir.astype(np.float32)
            norm = float(np.linalg.norm(d))
            d = d / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0], np.float32)
            pos = self._pos[idx]
            view = cam[None, :] - pos
            view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-6)
            right = np.cross(view, d[None, :])
            right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-6)
            half = (width * 0.5)[:, None] * right
            trail = (self._streak[idx] + width * 0.5)[:, None] * d[None, :]
            lead_l, lead_r = pos - half, pos + half
            tail_l, tail_r = lead_l - trail, lead_r - trail
            rows[idx, 0, 0:3] = lead_l
            rows[idx, 1, 0:3] = lead_r
            rows[idx, 2, 0:3] = tail_r
            rows[idx, 3, 0:3] = tail_l
            rows[idx, :, 3:6] = SMOKE_COLOR
            rows[idx, 0:2, 6] = alpha[:, None]
            rows[idx, 2:4, 6] = (alpha * SMOKE_TAIL_ALPHA)[:, None]
            rows[idx, :, 7:9] = _STREAK_UV

            # The streak is a strip along the flight path, so seen head-on it collapses to nothing.
            # A camera-facing disc at the puff centre keeps the puff visible from behind.
            a1 = np.cross(view, np.array([0.0, 0.0, 1.0], np.float32))
            a2 = np.cross(view, np.array([1.0, 0.0, 0.0], np.float32))
            across = np.where((np.linalg.norm(a1, axis=1) >= np.linalg.norm(a2, axis=1))[:, None], a1, a2)
            across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-6)
            up = np.cross(view, across)
            radius = (width * 0.5)[:, None]
            heads[idx, 0, 0:3] = pos - across * radius - up * radius
            heads[idx, 1, 0:3] = pos + across * radius - up * radius
            heads[idx, 2, 0:3] = pos + across * radius + up * radius
            heads[idx, 3, 0:3] = pos - across * radius + up * radius
            heads[idx, :, 3:6] = SMOKE_COLOR
            heads[idx, :, 6] = alpha[:, None]
            heads[idx, :, 7:9] = _STREAK_UV
        self._write(rows.reshape(-1, _ROW))
        self._write(heads.reshape(-1, _ROW), self._head_vdata)

    def _write(self, rows: np.ndarray, vdata=None) -> None:
        target = self._vdata if vdata is None else vdata
        target.modify_array(0).modify_handle().set_data(np.ascontiguousarray(rows, np.float32).tobytes())


class AfterburnerGlow:
    """Glow at each nozzle: nothing with the afterburner off, a bright plume and bloom sprite with it on.

    Additive light stays visible as an outline on a bright sky even at low alpha, so the dry state is fully off.

    ``level`` (0 = dry, 1 = full afterburner) eases toward the afterburner state so
    the glow lights and dies down over a fraction of a second.
    """

    def __init__(self, parent: NodePath) -> None:
        self.root = parent.attach_new_node("AfterburnerGlow")
        self.root.set_light_off(1)
        self.root.set_shader_off(1)
        self.root.set_depth_write(False)
        self.root.set_attrib(_additive_blend())
        self.root.set_transparency(TransparencyAttrib.M_alpha)
        self.root.set_bin(EFFECTS_BIN, GLOW_DRAW_ORDER)
        self.level = 0.0
        self._time = 0.0
        self.nozzles: list[NodePath] = []
        self._plumes: list[NodePath] = []
        self._sprites: list[NodePath] = []
        glow_tex = _glow_texture()
        half = GLOW_SPRITE_SIZE_M * 0.5
        for side, x in (("R", NOZZLE_OFFSET_X_M), ("L", -NOZZLE_OFFSET_X_M)):
            nozzle = self.root.attach_new_node(f"Nozzle_{side}")
            nozzle.set_pos(x, NOZZLE_AFT_Y_M, NOZZLE_HEIGHT_M)
            outer = nozzle.attach_new_node(_cone_geom(
                f"plume_outer_{side}", PLUME_R0_M, PLUME_R1_M, PLUME_LENGTH_M,
                (1.0, 0.72, 0.38, 1.0), (1.0, 0.35, 0.10, 0.0)))
            core = nozzle.attach_new_node(_cone_geom(
                f"plume_core_{side}", CORE_R0_M, CORE_R1_M, CORE_LENGTH_M,
                (1.0, 1.0, 0.92, 1.0), (1.0, 0.75, 0.35, 0.0)))
            card = CardMaker(f"glow_sprite_{side}")
            card.set_frame(-half, half, -half, half)
            sprite = nozzle.attach_new_node(card.generate())
            sprite.set_texture(glow_tex)
            sprite.set_billboard_point_eye()
            sprite.set_two_sided(True)
            sprite.set_y(-0.6)
            self.nozzles.append(nozzle)
            self._plumes.extend([outer, core])
            self._sprites.append(sprite)
        self._apply_level()

    def _apply_level(self) -> None:
        plume_alpha = AB_PLUME_ALPHA * self.level
        sprite_alpha = AB_SPRITE_ALPHA * self.level
        for plume in self._plumes:
            plume.set_color_scale(1.0, 1.0, 1.0, plume_alpha)
        for sprite in self._sprites:
            sprite.set_color_scale(1.0, 1.0, 1.0, sprite_alpha)

    def update(self, dt: float, afterburner: bool) -> None:
        dt = max(0.0, float(dt))
        self._time += dt
        target = 1.0 if afterburner else 0.0
        tau = AB_TAU_UP_S if target > self.level else AB_TAU_DOWN_S
        self.level = min(1.0, max(0.0, self.level + (target - self.level) * smoothing_alpha(dt, tau)))
        self._apply_level()
        lvl = self.level
        flicker = 1.0 + lvl * (0.05 * math.sin(self._time * 37.0) + 0.03 * math.sin(self._time * 53.0 + 1.3))
        stretch = 1.0 + lvl * (0.08 * math.sin(self._time * 23.0) + 0.04 * math.sin(self._time * 61.0))
        girth = 1.0 + lvl * 0.03 * math.sin(self._time * 41.0)
        for plume in self._plumes:
            plume.set_scale(girth, stretch * flicker, girth)


class FlightEffects:
    """Owns the smoke trail and afterburner glow for one aircraft.

    ``update`` takes the simulation's own state (true airspeed, afterburner
    toggle, pause) and the camera position; it never writes back to them.
    """

    def __init__(self, render: NodePath, aircraft: NodePath, *, smoke: bool = True, glow: bool = True) -> None:
        self.render = render
        self.aircraft = aircraft
        self.smoke = SmokeTrail(render) if smoke else None
        self.glow = AfterburnerGlow(aircraft) if glow else None
        self._prev_pos: Optional[np.ndarray] = None
        self._dir = np.array([0.0, 1.0, 0.0], np.float32)

    def reset(self) -> None:
        if self.smoke is not None:
            self.smoke.reset()
        self._prev_pos = None

    def _world_emitters(self) -> np.ndarray:
        pts = [self.render.get_relative_point(self.aircraft, Point3(*p)) for p in SMOKE_EMITTERS_M]
        return np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)

    def update(self, dt: float, tas_mps: float, afterburner: bool,
               camera_pos: Sequence[float], paused: bool = False) -> None:
        dt = 0.0 if paused else max(0.0, float(dt))
        p = self.aircraft.get_pos(self.render)
        pos = np.array([p.x, p.y, p.z], dtype=np.float32)
        if self._prev_pos is None or float(np.linalg.norm(pos - self._prev_pos)) > TELEPORT_M:
            self.reset()
            nose = self.render.get_relative_vector(self.aircraft, Vec3(0.0, 1.0, 0.0))
            self._dir = np.array([nose.x, nose.y, nose.z], dtype=np.float32)
        elif dt > 0.0:
            delta = pos - self._prev_pos
            step = float(np.linalg.norm(delta))
            if step > 1e-4:
                alpha = smoothing_alpha(dt, DIRECTION_TAU_S)
                blended = self._dir + (delta / step - self._dir) * alpha
                self._dir = (blended / max(float(np.linalg.norm(blended)), 1e-6)).astype(np.float32)
        self._prev_pos = pos
        if self.smoke is not None:
            self.smoke.update(dt, self._world_emitters(), tas_mps, camera_pos, self._dir,
                              emitting=not paused)
        if self.glow is not None:
            self.glow.update(dt, afterburner)

    @property
    def smoke_puffs(self) -> int:
        return 0 if self.smoke is None else self.smoke.live_count

    @property
    def afterburner_level(self) -> float:
        return 0.0 if self.glow is None else self.glow.level
