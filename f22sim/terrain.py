"""DEM-backed terrain: fast MSL height queries plus a Panda3D renderable mesh.

``Heightfield`` is pure numpy (no Panda3D) and answers ``height_at`` with
bilinear sampling. ``Terrain`` wraps it and builds a ShaderTerrainMesh (GPU
chunked LOD, elevation-coloured GLSL) with a GeoMipTerrain fallback, plus a
flat runway quad at the origin.

Coordinates: +X east, +Y north, +Z up in true MSL metres (see ``LocalFrame``).
"""
from __future__ import annotations

import importlib.util
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .geo import LocalFrame

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_DEM_CELLS = 4096  # per side, keeps the in-memory DEM below ~64 MB
MAX_MESH_RES = 2048  # heightfield texture side (power of two)
MIN_MESH_RES = 64
# The runway pavement sits on the flattened strip. Anything larger than a few
# centimetres would bury the tyres and lower fuselage of an aircraft at rest.
RUNWAY_LIFT_M = 0.03
RUNWAY_DEPTH_OFFSET = 4
# Flat apron past each pavement end so a jet spawned at the threshold sits on the runway plane.
RUNWAY_PAD_M = 200.0


# --------------------------------------------------------------------------- #
# Heightfield (numpy only)
# --------------------------------------------------------------------------- #
class Heightfield:
    """Regular south-to-north grid of MSL elevations in local metres.

    ``data[j, i]`` is the elevation at ``(x0 + i*sx, y0 + j*sy)``; row 0 is the
    southern edge. Queries outside the grid clamp to the nearest edge value.
    """

    def __init__(self, data: np.ndarray, x0: float, y0: float, sx: float, sy: float) -> None:
        arr = np.ascontiguousarray(data, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            raise ValueError("heightfield needs a 2-D array of at least 2x2 samples")
        if sx <= 0 or sy <= 0:
            raise ValueError("grid spacing must be positive")
        if not np.isfinite(arr).all():
            raise ValueError("heightfield contains non-finite values")
        self.data = arr
        self.x0, self.y0, self.sx, self.sy = float(x0), float(y0), float(sx), float(sy)
        self.ny, self.nx = arr.shape

    @property
    def x_max(self) -> float:
        return self.x0 + (self.nx - 1) * self.sx

    @property
    def y_max(self) -> float:
        return self.y0 + (self.ny - 1) * self.sy

    def height_at(self, x_m: float, y_m: float) -> float:
        """Bilinear elevation (MSL m) at a local point; edge value outside the grid."""
        fx = (x_m - self.x0) / self.sx
        fy = (y_m - self.y0) / self.sy
        nx1, ny1 = self.nx - 1, self.ny - 1
        fx = 0.0 if fx < 0.0 else (nx1 if fx > nx1 else fx)
        fy = 0.0 if fy < 0.0 else (ny1 if fy > ny1 else fy)
        i = int(fx)
        j = int(fy)
        if i >= nx1:
            i = nx1 - 1
        if j >= ny1:
            j = ny1 - 1
        tx = fx - i
        ty = fy - j
        d = self.data
        h0 = d[j, i] * (1.0 - tx) + d[j, i + 1] * tx
        h1 = d[j + 1, i] * (1.0 - tx) + d[j + 1, i + 1] * tx
        return float(h0 * (1.0 - ty) + h1 * ty)

    def sample(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorised ``height_at`` for broadcastable arrays of local coordinates."""
        fx = np.clip((np.asarray(xs, dtype=np.float64) - self.x0) / self.sx, 0.0, self.nx - 1)
        fy = np.clip((np.asarray(ys, dtype=np.float64) - self.y0) / self.sy, 0.0, self.ny - 1)
        i = np.minimum(fx.astype(np.intp), self.nx - 2)
        j = np.minimum(fy.astype(np.intp), self.ny - 2)
        tx = fx - i
        ty = fy - j
        d = self.data
        h0 = d[j, i] * (1.0 - tx) + d[j, i + 1] * tx
        h1 = d[j + 1, i] * (1.0 - tx) + d[j + 1, i + 1] * tx
        return (h0 * (1.0 - ty) + h1 * ty).astype(np.float32)

    def with_runway(self, heading_deg: float, length_m: float, width_m: float,
                    margin_m: float = 300.0, carve_m: float = 0.0,
                    pad_m: float = RUNWAY_PAD_M) -> "Heightfield":
        """Copy with a level runway strip at the origin, blended smoothly into the terrain.

        The flat region is the pavement plus ``pad_m`` past each end, at the runway
        elevation (minus ``carve_m``), so the terrain under a spawn at the threshold matches
        the runway card.
        """
        elev = self.height_at(0.0, 0.0)
        half_l, half_w = 0.5 * length_m + max(pad_m, 0.0), 0.5 * width_m
        reach = math.hypot(half_l, half_w) + margin_m
        i0 = max(0, int(math.floor((-reach - self.x0) / self.sx)))
        i1 = min(self.nx, int(math.ceil((reach - self.x0) / self.sx)) + 1)
        j0 = max(0, int(math.floor((-reach - self.y0) / self.sy)))
        j1 = min(self.ny, int(math.ceil((reach - self.y0) / self.sy)) + 1)
        out = self.data.copy()
        if i1 <= i0 or j1 <= j0:
            return Heightfield(out, self.x0, self.y0, self.sx, self.sy)
        xs = self.x0 + np.arange(i0, i1) * self.sx
        ys = self.y0 + np.arange(j0, j1) * self.sy
        gx, gy = np.meshgrid(xs, ys)
        th = math.radians(heading_deg)
        along = gx * math.sin(th) + gy * math.cos(th)
        across = gx * math.cos(th) - gy * math.sin(th)
        dist = np.hypot(np.maximum(np.abs(along) - half_l, 0.0), np.maximum(np.abs(across) - half_w, 0.0))
        t = np.clip(dist / margin_m, 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        win = out[j0:j1, i0:i1]
        patch = elev * (1.0 - t) + win * t
        on_strip = (np.abs(along) <= half_l) & (np.abs(across) <= half_w)
        patch = np.where(on_strip, elev - carve_m, patch)
        out[j0:j1, i0:i1] = patch
        return Heightfield(out, self.x0, self.y0, self.sx, self.sy)


# --------------------------------------------------------------------------- #
# DEM loading
# --------------------------------------------------------------------------- #
def resolve_dem_path(dem_path: str | Path) -> Path:
    """Resolve a config DEM path against cwd, then the project root."""
    p = Path(dem_path)
    if p.is_absolute() or p.exists():
        return p
    return PROJECT_ROOT / p


def geographic_bounds(path: Path) -> tuple[float, float, float, float]:
    """Return ``(west, south, east, north)`` degrees for a DEM GeoTIFF.

    Projected rasters are transformed to EPSG:4326. This is the bbox
    ``tools/fetch_imagery.py`` downloads, and the rectangle the drape uses.
    """
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(path) as src:
        left, bottom, right, top = src.bounds
        if src.crs is not None and not src.crs.is_geographic:
            left, bottom, right, top = transform_bounds(
                src.crs, "EPSG:4326", left, bottom, right, top, densify_pts=21
            )
    west, east = (left, right) if left <= right else (right, left)
    south, north = (bottom, top) if bottom <= top else (top, bottom)
    if not (east > west and north > south):
        raise ValueError(f"{path} has an empty geographic extent")
    return float(west), float(south), float(east), float(north)


def _load_procedural(frame: LocalFrame, size_km: float, res_m: float, heading_deg: float) -> Heightfield:
    path = PROJECT_ROOT / "data" / "fetch_dem.py"
    spec = importlib.util.spec_from_file_location("_f22_fetch_dem", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"cannot load procedural DEM generator at {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bbox = mod.bbox_for(frame.origin_lat, frame.origin_lon, size_km)
    data = mod.procedural_dem(bbox, res_m, runway_heading_deg=heading_deg)
    return _heightfield_from_geographic(data, bbox, frame)


def _heightfield_from_geographic(data: np.ndarray, bbox: tuple[float, float, float, float],
                                 frame: LocalFrame) -> Heightfield:
    """Build a Heightfield from a north-up lat/lon raster covering ``bbox`` (W, S, E, N)."""
    west, south, east, north = bbox
    h, w = data.shape
    k = max(1, math.ceil(max(h, w) / MAX_DEM_CELLS))
    if k > 1:
        data = data[::k, ::k]
        h, w = data.shape
    dlon = (east - west) / w * k
    dlat = (north - south) / h * k
    south_up = np.flipud(data)
    x0, y0 = frame.to_local(south + 0.5 * dlat, west + 0.5 * dlon)
    return Heightfield(south_up, x0, y0, dlon * frame.m_per_deg_lon, dlat * frame.m_per_deg_lat)


def load_heightfield(path: Path, frame: LocalFrame) -> Heightfield:
    """Read a DEM GeoTIFF (any CRS; reprojected to lat/lon if needed) into a Heightfield."""
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    with rasterio.open(path) as src:
        nodata = src.nodata
        crs = src.crs
        if crs is not None and not crs.is_geographic:
            dst_t, dw, dh = calculate_default_transform(crs, "EPSG:4326", src.width, src.height, *src.bounds)
            dst = np.full((dh, dw), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1), destination=dst, src_transform=src.transform, src_crs=crs,
                src_nodata=nodata, dst_transform=dst_t, dst_crs="EPSG:4326", dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            data, transform = dst, dst_t
            nodata = None
        else:
            data = src.read(1).astype(np.float32)
            transform = src.transform
    if transform.b != 0 or transform.d != 0:
        raise ValueError("rotated rasters are not supported")
    h, w = data.shape
    bad = ~np.isfinite(data) | (data < -1000.0)
    if nodata is not None:
        bad |= data == nodata
    if bad.all():
        raise ValueError(f"{path} contains no valid elevation samples")
    if bad.any():
        data = np.where(bad, np.float32(data[~bad].mean()), data)
    west, north = transform.c, transform.f
    east = west + transform.a * w
    south = north + transform.e * h
    if transform.e > 0:  # south-up raster
        data = np.flipud(data)
        south, north = north, south
    return _heightfield_from_geographic(data, (west, south, east, north), frame)


# --------------------------------------------------------------------------- #
# Colouring
# --------------------------------------------------------------------------- #
_COLOR_STOPS = np.array(
    [
        (-200.0, 0.50, 0.46, 0.32),
        (500.0, 0.74, 0.64, 0.46),  # desert tan
        (900.0, 0.66, 0.52, 0.37),  # sandstone / brown
        (1400.0, 0.52, 0.42, 0.33),
        (1900.0, 0.46, 0.42, 0.39),  # rock
        (2600.0, 0.55, 0.53, 0.50),
        (3000.0, 0.92, 0.93, 0.95),  # snow line
        (6000.0, 1.00, 1.00, 1.00),
    ],
    dtype=np.float32,
)
_ROCK = np.array([0.43, 0.39, 0.36], dtype=np.float32)
_SUN = np.array([-0.45, -0.35, 0.82], dtype=np.float32)  # toward the sun, from SW-ish high sun


def elevation_colors(heights: np.ndarray, step_x: float, step_y: float) -> np.ndarray:
    """RGB (float 0..1, same shape + 3) by elevation and slope, with baked hillshade."""
    h = heights.astype(np.float32)
    base = np.stack([np.interp(h, _COLOR_STOPS[:, 0], _COLOR_STOPS[:, c]) for c in (1, 2, 3)], axis=-1)
    gy, gx = np.gradient(h, step_y, step_x)
    slope = np.hypot(gx, gy)
    rock_mix = np.clip((slope - 0.35) / 0.55, 0.0, 1.0)[..., None]
    snow = np.clip((h - 2900.0) / 200.0, 0.0, 1.0)[..., None] * (1.0 - 0.6 * rock_mix)
    rgb = base * (1.0 - rock_mix) + _ROCK * rock_mix
    rgb = rgb * (1.0 - snow) + 0.95 * snow
    norm = np.sqrt(gx * gx + gy * gy + 1.0)
    sun = _SUN / np.linalg.norm(_SUN)
    lit = (-gx * sun[0] - gy * sun[1] + sun[2]) / norm
    shade = 0.82 + 0.35 * np.clip(lit, 0.0, 1.0)
    return np.clip(rgb * shade[..., None], 0.0, 1.0).astype(np.float32)


def _next_pow2_at_least(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


@dataclass(frozen=True)
class _Runway:
    enabled: bool
    heading_deg: float
    length_m: float
    width_m: float


class Terrain:
    """Renderable terrain for the sim. See module docstring for conventions.

    Config keys (all optional): ``[location] dem_path, runway, runway_heading_deg,
    runway_length_m, runway_width_m, procedural_size_km``; ``[graphics]
    terrain_size_m, view_distance_m, terrain_backend ("geomip" default | "shader" experimental)``.
    Visual keys (``sun_*``, ``fog_*``, ``imagery``, ``detail_strength``, ``terrain_sun_color``,
    ``terrain_ambient``) are read with defaults; see ``f22sim/shaders/material.py``.
    """

    def __init__(self, base: Any, config: Mapping[str, Any], frame: LocalFrame) -> None:
        loc = config.get("location", {}) or {}
        gfx = config.get("graphics", {}) or {}
        self.frame = frame
        self._runway = _Runway(
            bool(loc.get("runway", True)),
            float(loc.get("runway_heading_deg", 32.0)),
            float(loc.get("runway_length_m", 3000.0)),
            float(loc.get("runway_width_m", 60.0)),
        )
        self.view_distance_m = float(gfx.get("view_distance_m", 60000.0))
        self._gfx = gfx
        self._geomip: Any = None
        self.backend = "none"
        self.surface = "none"
        self.dem_path: Path | None = None

        field = self._load_field(loc)
        if self._runway.enabled:
            field = field.with_runway(self._runway.heading_deg, self._runway.length_m, self._runway.width_m)
        self.heightfield = field
        self.elevation_at_origin = field.height_at(0.0, 0.0)

        size_cfg = gfx.get("terrain_size_m")
        self._build_mesh(base, field, float(size_cfg) if size_cfg else None, str(gfx.get("terrain_backend", "geomip")))
        if self._runway.enabled:
            self._build_runway()

    # -- public API ------------------------------------------------------- #
    def height_at(self, x_m: float, y_m: float) -> float:
        """Terrain elevation in MSL metres (bilinear; edge value outside the DEM)."""
        return self.heightfield.height_at(x_m, y_m)

    def update(self, camera_pos: Any) -> None:
        """Per-frame LOD update. ShaderTerrainMesh LOD is automatic; GeoMip needs the focal point."""
        from panda3d.core import Vec3

        cam = Vec3(float(camera_pos[0]), float(camera_pos[1]), float(camera_pos[2]))
        mesh = getattr(self, "_mesh_np", None)
        if mesh is not None and not mesh.is_empty():
            mesh.set_shader_input("wspos_camera", cam)
        if self._geomip is None:
            return
        x, y = float(camera_pos[0]), float(camera_pos[1])
        self._geomip.set_focal_point(self._geomip_to_image(x, y))
        self._geomip.update()

    # -- loading ---------------------------------------------------------- #
    def _load_field(self, loc: Mapping[str, Any]) -> Heightfield:
        path = resolve_dem_path(str(loc.get("dem_path", "data/sample_dem.tif")))
        if path.exists():
            self.dem_path = path
            return load_heightfield(path, self.frame)
        log.warning("DEM %s not found; using procedural terrain", path)
        return _load_procedural(self.frame, float(loc.get("procedural_size_km", 40.0)), 30.0,
                                self._runway.heading_deg)

    # -- mesh ------------------------------------------------------------- #
    def _square_region(self, field: Heightfield, size_m: float | None, n: int) -> tuple[float, float, float]:
        """(x_start, y_start, step) of an n-sample square grid centred on the origin where possible."""
        side = min(field.x_max - field.x0, field.y_max - field.y0)
        if size_m:
            side = min(side, max(size_m, 100.0))
        cx = min(max(0.0, field.x0 + side / 2), field.x_max - side / 2)
        cy = min(max(0.0, field.y0 + side / 2), field.y_max - side / 2)
        return cx - side / 2, cy - side / 2, side / (n - 1)

    def _mesh_resolution(self, field: Heightfield, size_m: float | None, extra: int = 0) -> int:
        side = min(field.x_max - field.x0, field.y_max - field.y0)
        if size_m:
            side = min(side, max(size_m, 100.0))
        cells = side / min(field.sx, field.sy)
        n = _next_pow2_at_least(int(cells))
        return int(min(max(n, MIN_MESH_RES), MAX_MESH_RES)) + extra

    def _grid_samples(self, field: Heightfield, size_m: float | None, n: int) -> tuple[np.ndarray, float, float, float]:
        x_start, y_start, step = self._square_region(field, size_m, n)
        xs = x_start + np.arange(n) * step
        ys = y_start + np.arange(n) * step
        return field.sample(xs[None, :], ys[:, None]), x_start, y_start, step

    def _build_mesh(self, base: Any, field: Heightfield, size_m: float | None, backend: str) -> None:
        from panda3d.core import NodePath

        self.node = NodePath("terrain")
        self.node.reparent_to(base.render)
        if backend != "geomip":
            try:
                self._build_shader_mesh(base, field, size_m)
                self.backend = "shader"
                return
            except Exception:  # noqa: BLE001 - fall back to a GPU-agnostic path
                log.exception("ShaderTerrainMesh failed; falling back to GeoMipTerrain")
                for child in self.node.get_children():
                    child.remove_node()
        self._build_geomip(base, field, size_m)
        self.backend = "geomip"

    def _color_texture(self, heights: np.ndarray, step: float) -> Any:
        from panda3d.core import SamplerState, Texture

        n = heights.shape[0]
        rgb = elevation_colors(heights, step, step)
        bgra = np.empty((n, n, 4), dtype=np.uint8)
        bgra[..., 0] = (rgb[..., 2] * 255.0 + 0.5).astype(np.uint8)
        bgra[..., 1] = (rgb[..., 1] * 255.0 + 0.5).astype(np.uint8)
        bgra[..., 2] = (rgb[..., 0] * 255.0 + 0.5).astype(np.uint8)
        bgra[..., 3] = 255
        tex = Texture("terrain-colors")
        tex.setup_2d_texture(n, n, Texture.T_unsigned_byte, Texture.F_rgba8)
        tex.set_ram_image(bgra.tobytes())
        tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
        tex.set_magfilter(SamplerState.FT_linear)
        tex.set_wrap_u(SamplerState.WM_clamp)
        tex.set_wrap_v(SamplerState.WM_clamp)
        tex.set_anisotropic_degree(8)
        return tex

    def _imagery_frame(self, x_start: float, y_start: float, step: float, n: int) -> tuple[tuple[float, float], tuple[float, float]]:
        """Local-metre UV frame covering the DEM raster (or the mesh, if there is no file)."""
        if self.dem_path is not None:
            try:
                west, south, east, north = geographic_bounds(self.dem_path)
                x0, y0 = self.frame.to_local(south, west)
                x1, y1 = self.frame.to_local(north, east)
                return (x0, y0), (x1 - x0, y1 - y0)
            except Exception:  # noqa: BLE001 - a bad sidecar raster must not kill the mesh
                log.exception("DEM bounds unavailable; imagery UV falls back to the mesh square")
        span = max((n - 1) * step, 1.0)
        return (x_start, y_start), (span, span)

    def _apply_surface(self, base: Any, np_mesh: Any, heights: np.ndarray, x_start: float,
                       y_start: float, step: float, vertex_shader: str) -> None:
        from .shaders.material import bind_terrain_material, imagery_sidecar

        n = int(heights.shape[0])
        origin, span = self._imagery_frame(x_start, y_start, step, n)
        sidecar = imagery_sidecar(self.dem_path) if self.dem_path is not None else None
        try:
            self.surface = bind_terrain_material(
                np_mesh, base=base, vertex_shader=vertex_shader, origin_xy=origin, span_xy=span,
                elev_min=float(heights.min()), elev_span=float(heights.max() - heights.min()),
                view_distance=self.view_distance_m, gfx=self._gfx, imagery_path=sidecar,
            )
            log.info("Terrain surface: %s%s", self.surface, f" ({sidecar.name})" if sidecar and self.surface == "imagery" else "")
            return
        except Exception:  # noqa: BLE001 - baked colormap still draws if GLSL fails
            log.exception("Terrain surface shader failed; using baked colormap")
        np_mesh.set_shader_off(1)
        from panda3d.core import TextureStage

        np_mesh.set_texture(TextureStage.get_default(), self._color_texture(heights[: max(n - 1, 1), : max(n - 1, 1)], step))
        self.surface = "colormap"

    def _build_shader_mesh(self, base: Any, field: Heightfield, size_m: float | None) -> None:
        from panda3d.core import SamplerState, ShaderTerrainMesh, Texture

        n = self._mesh_resolution(field, size_m)
        heights, x_start, y_start, step = self._grid_samples(field, size_m, n)
        h_min, h_max = float(heights.min()), float(heights.max())
        h_range = max(h_max - h_min, 1.0)
        norm = ((heights - h_min) / h_range).astype(np.float32)

        hf = Texture("terrain-heightfield")
        hf.setup_2d_texture(n, n, Texture.T_float, Texture.F_r32)
        hf.set_ram_image(np.ascontiguousarray(norm).tobytes())
        hf.set_minfilter(SamplerState.FT_linear)
        hf.set_magfilter(SamplerState.FT_linear)
        hf.set_wrap_u(SamplerState.WM_clamp)
        hf.set_wrap_v(SamplerState.WM_clamp)

        mesh = ShaderTerrainMesh()
        mesh.heightfield = hf
        mesh.target_triangle_width = 8.0
        mesh.generate()
        np_mesh = self.node.attach_new_node(mesh)
        extent = n * step  # texel i is centred on x_start + i*step
        np_mesh.set_pos(x_start - 0.5 * step, y_start - 0.5 * step, h_min)
        np_mesh.set_scale(extent, extent, h_range)
        self._apply_surface(base, np_mesh, heights, x_start, y_start, step, "terrain_stm.vert.glsl")
        self._mesh_np = np_mesh

    def _build_geomip(self, base: Any, field: Heightfield, size_m: float | None) -> None:
        from panda3d.core import GeoMipTerrain, PNMImage, Texture

        n = self._mesh_resolution(field, size_m) + 1  # 2^k + 1 required
        heights, x_start, y_start, step = self._grid_samples(field, size_m, n)
        h_min, h_max = float(heights.min()), float(heights.max())
        h_range = max(h_max - h_min, 1.0)
        u16 = np.round((heights - h_min) / h_range * 65535.0).astype("<u2")
        tex = Texture("geomip-heights")
        tex.setup_2d_texture(n, n, Texture.T_unsigned_short, Texture.F_luminance)
        tex.set_ram_image(np.ascontiguousarray(u16).tobytes())
        pnm = PNMImage()
        tex.store(pnm)

        gm = GeoMipTerrain("terrain-geomip")
        gm.set_heightfield(pnm)
        gm.set_block_size(32)
        gm.set_near(300.0 / step)
        gm.set_far(self.view_distance_m / step)
        gm.set_bruteforce(False)
        gm.generate()
        # Scale lives on a parent: a scaled GeoMip root makes its LOD selection see every
        # block as far away, so the whole terrain stays at the coarsest level.
        frame_np = self.node.attach_new_node("terrain-geomip-frame")
        frame_np.set_pos(x_start, y_start, h_min)
        frame_np.set_scale(step, step, h_range)
        root = gm.get_root()
        root.reparent_to(frame_np)
        self._apply_surface(base, root, heights, x_start, y_start, step, "terrain_geomip.vert.glsl")
        self._geomip = gm
        self._geomip_origin = (x_start, y_start, step)
        self._geomip_h = (h_min, h_range)
        self._mesh_np = root

    def _geomip_to_image(self, x: float, y: float) -> tuple[float, float]:
        x_start, y_start, step = self._geomip_origin
        return (x - x_start) / step, (y - y_start) / step

    # -- runway ----------------------------------------------------------- #
    def _build_runway(self) -> None:
        from panda3d.core import CardMaker, NodePath, TextureStage

        from .shaders.material import runway_texture

        rw = self._runway
        root = NodePath("runway")
        root.reparent_to(self.node)
        root.set_pos(0.0, 0.0, self.elevation_at_origin + RUNWAY_LIFT_M)
        root.set_h(-rw.heading_deg)
        root.set_light_off(1)
        root.set_shader_off(1)
        root.set_two_sided(False)
        root.set_bin("fixed", 30)

        cm = CardMaker("runway-pavement")
        cm.set_frame(-rw.width_m / 2, rw.width_m / 2, -rw.length_m / 2, rw.length_m / 2)
        cm.set_has_uvs(True)
        card = root.attach_new_node(cm.generate())
        card.set_p(-90)
        card.set_depth_write(True, 1)
        card.set_depth_offset(RUNWAY_DEPTH_OFFSET)
        card.set_pos(0.0, 0.0, 0.0)
        stage = TextureStage("runway-albedo")
        card.set_texture(stage, runway_texture())
        card.set_color(1.0, 1.0, 1.0, 1.0)
        self.runway_node = root
