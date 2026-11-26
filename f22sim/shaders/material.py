"""Shared graphics helpers: sun/colour config readers and the ground texture.

Graphics keys (all optional, read with defaults so ``config.toml`` can omit them):

- ``sun_heading_deg`` / ``sun_pitch_deg``: directional light HPR. Pitch below 0 aims down.
- ``fog_color``, ``fog_start_ratio``, ``fog_end_ratio``: aerial perspective vs the terrain view distance.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

log = logging.getLogger(__name__)

SHADER_DIR = Path(__file__).resolve().parent

GROUND_TEX_PX = 512
GROUND_ALBEDO = (0.47, 0.42, 0.32)
DEFAULT_FOG = (0.83, 0.71, 0.56)
DEFAULT_HORIZON = (0.83, 0.71, 0.56)
DEFAULT_ZENITH = (0.26, 0.48, 0.84)


def sun_rays(heading_deg: float, pitch_deg: float) -> tuple[float, float, float]:
    """World direction a Panda directional light travels after ``set_hpr(heading, pitch, 0)``.

    Matches NodePath +Y. Z is negative when the light aims downward.
    """
    heading = math.radians(heading_deg)
    pitch = math.radians(pitch_deg)
    cp = math.cos(pitch)
    return (-math.sin(heading) * cp, math.cos(heading) * cp, math.sin(pitch))


def toward_sun(heading_deg: float, pitch_deg: float) -> tuple[float, float, float]:
    """Unit vector pointing at the sun (opposite the light rays)."""
    x, y, z = sun_rays(heading_deg, pitch_deg)
    length = math.sqrt(x * x + y * y + z * z) or 1.0
    return (-x / length, -y / length, -z / length)


def fnum(gfx: Mapping[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    """Read a graphics float, falling back when the value is missing or out of range."""
    raw = gfx.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        log.warning("graphics.%s=%r is not a number; using %s", key, raw, default)
        return default
    if not math.isfinite(value) or not lo <= value <= hi:
        log.warning("graphics.%s=%r outside %s..%s; using %s", key, raw, lo, hi, default)
        return default
    return value


def rgb3(gfx: Mapping[str, Any], key: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
    """Read an RGB triple (list or comma/space string)."""
    raw = gfx.get(key, None)
    if raw is None:
        return default
    try:
        parts = [float(x) for x in raw.replace(",", " ").split()] if isinstance(raw, str) else [float(x) for x in raw]
        if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
            raise ValueError
    except (TypeError, ValueError, AttributeError):
        log.warning("graphics.%s=%r is not an RGB triple; using %s", key, raw, default)
        return default
    return (parts[0], parts[1], parts[2])


def flag(gfx: Mapping[str, Any], key: str, default: bool) -> bool:
    raw = gfx.get(key, default)
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def tileable_noise(size: int, cells: int, seed: int) -> np.ndarray:
    """Smooth value noise on a ``size`` x ``size`` grid that wraps at both edges."""
    rng = np.random.default_rng(seed)
    grid = rng.random((cells, cells), dtype=np.float32)
    coords = np.linspace(0.0, cells, size, endpoint=False)
    i0 = np.floor(coords).astype(np.int32)
    f = coords - i0
    f = f * f * (3.0 - 2.0 * f)
    i1 = (i0 + 1) % cells
    fy = f[:, None]
    fx = f[None, :]
    g00 = grid[np.ix_(i0, i0)]
    g10 = grid[np.ix_(i0, i1)]
    g01 = grid[np.ix_(i1, i0)]
    g11 = grid[np.ix_(i1, i1)]
    return (g00 * (1.0 - fx) + g10 * fx) * (1.0 - fy) + (g01 * (1.0 - fx) + g11 * fx) * fy


def _ground_array(size: int = GROUND_TEX_PX) -> np.ndarray:
    """Tileable dry-scrub albedo: three octaves of value noise around ``GROUND_ALBEDO``."""
    octaves = (
        0.50 * tileable_noise(size, 8, 101)
        + 0.32 * tileable_noise(size, 32, 102)
        + 0.18 * tileable_noise(size, 128, 103)
    )
    lum = 1.0 + 0.22 * (octaves - float(octaves.mean()))
    rgb = np.stack([GROUND_ALBEDO[c] * lum for c in range(3)], axis=-1)
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


_GROUND_TEX: Any = None


def _texture_from_rgb(name: str, rgb: np.ndarray, *, repeat: bool = False, anisotropy: int = 8) -> Any:
    from panda3d.core import SamplerState, Texture

    # Panda reads 8-bit F_rgb ram images in B,G,R byte order; without this swap reds show as blue.
    rgb = np.ascontiguousarray(rgb[..., ::-1], dtype=np.uint8)
    height, width = rgb.shape[:2]
    wrap = SamplerState.WM_repeat if repeat else SamplerState.WM_clamp
    tex = Texture(name)
    tex.setup_2d_texture(width, height, Texture.T_unsigned_byte, Texture.F_rgb)
    tex.set_ram_image(rgb.tobytes())
    tex.set_wrap_u(wrap)
    tex.set_wrap_v(wrap)
    tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_anisotropic_degree(anisotropy)
    return tex


def ground_texture() -> Any:
    """Repeating ground albedo generated in memory (no file on disk), cached."""
    global _GROUND_TEX
    if _GROUND_TEX is None:
        _GROUND_TEX = _texture_from_rgb("ground-albedo", _ground_array(), repeat=True, anisotropy=16)
    return _GROUND_TEX
