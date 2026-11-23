"""Download a USGS 3DEP DEM around a lat/lon and write it as a GeoTIFF.

Usage (from the workspace root)::

    .venv\\Scripts\\python data\\fetch_dem.py --lat 36.236 --lon -115.034 --size-km 40 --res-m 30 --out data/sample_dem.tif

Source: USGS National Map 3DEPElevation ImageServer ``exportImage`` (public, no key).
If the download fails (offline, outside US coverage, server error) a procedural
fractal-noise DEM with a flat runway strip at the origin is written instead, so
the simulator always has terrain. Use ``--procedural`` to force that.

Output: single-band float32 GeoTIFF, EPSG:4326, elevation in metres MSL.
"""
from __future__ import annotations

import argparse
import io
import math
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

EXPORT_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
NODATA = -9999.0
MAX_PIXELS = 4000  # server-side exportImage limit per side
M_PER_DEG_LAT = 111_132.0


def bbox_for(lat: float, lon: float, size_km: float) -> tuple[float, float, float, float]:
    """Return (west, south, east, north) degrees for a square of ``size_km`` around lat/lon."""
    half_m = size_km * 500.0
    dlat = half_m / M_PER_DEG_LAT
    dlon = half_m / (111_320.0 * math.cos(math.radians(lat)))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def grid_shape(bbox: tuple[float, float, float, float], res_m: float) -> tuple[int, int]:
    """(height, width) in pixels for the requested resolution, capped at MAX_PIXELS."""
    west, south, east, north = bbox
    lat_c = 0.5 * (south + north)
    w_m = (east - west) * 111_320.0 * math.cos(math.radians(lat_c))
    h_m = (north - south) * M_PER_DEG_LAT
    return (
        max(2, min(MAX_PIXELS, round(h_m / res_m))),
        max(2, min(MAX_PIXELS, round(w_m / res_m))),
    )


def _write_geotiff(path: Path, data: np.ndarray, bbox: tuple[float, float, float, float]) -> None:
    import rasterio
    from rasterio.transform import from_bounds

    height, width = data.shape
    transform = from_bounds(*bbox, width, height)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="float32", crs="EPSG:4326", transform=transform, nodata=NODATA,
        compress="deflate", predictor=3,
    ) as dst:
        dst.write(data.astype("float32"), 1)


def _fill_nodata(data: np.ndarray, nodata_mask: np.ndarray) -> np.ndarray:
    """Fill holes with the mean of valid pixels (rare; 3DEP is gap-free over CONUS)."""
    if not nodata_mask.any():
        return data
    if nodata_mask.all():
        raise ValueError("DEM contains no valid pixels")
    out = data.copy()
    out[nodata_mask] = float(data[~nodata_mask].mean())
    return out


def download_3dep(bbox: tuple[float, float, float, float], res_m: float, timeout: float = 120.0) -> np.ndarray:
    """Fetch elevation (float32, metres, north-up) for ``bbox`` from the 3DEP ImageServer."""
    import rasterio

    height, width = grid_shape(bbox, res_m)
    params = {
        "bbox": ",".join(f"{v:.8f}" for v in bbox),
        "bboxSR": "4326",
        "imageSR": "4326",
        "size": f"{width},{height}",
        "format": "tiff",
        "pixelType": "F32",
        "noData": str(NODATA),
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    url = EXPORT_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "f22sim-dem-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()
    if payload[:4] not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        raise ValueError(f"server did not return a GeoTIFF: {payload[:200]!r}")
    with rasterio.MemoryFile(io.BytesIO(payload).getvalue()) as mem, mem.open() as src:
        arr = src.read(1).astype("float32")
        nd = src.nodata
    mask = ~np.isfinite(arr) | (arr <= -1000.0) | (arr == (nd if nd is not None else NODATA))
    arr = _fill_nodata(arr, mask)
    if arr.shape != (height, width):
        raise ValueError(f"unexpected raster shape {arr.shape}")
    return arr


def procedural_dem(
    bbox: tuple[float, float, float, float], res_m: float, base_elev_m: float = 600.0,
    seed: int = 22, runway_heading_deg: float = 0.0,
) -> np.ndarray:
    """Fractal-noise terrain (diamond-free spectral synthesis) with a flat runway strip at the centre."""
    height, width = grid_shape(bbox, res_m)
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.rfftfreq(width)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    spectrum = f ** -2.2  # ~ fractal dimension 2.4 mountains
    spectrum[0, 0] = 0.0
    phase = rng.uniform(0, 2 * np.pi, spectrum.shape)
    field = np.fft.irfft2(spectrum * np.exp(1j * phase), s=(height, width))
    field = (field - field.mean()) / (field.std() + 1e-9)
    elev = base_elev_m + 350.0 * field
    # Ridged mountain range to the north-west for visual interest.
    yy, xx = np.mgrid[0:height, 0:width]
    ridge = np.exp(-(((xx - 0.2 * width) ** 2 + (yy - 0.2 * height) ** 2) / (0.18 * width) ** 2))
    elev += 900.0 * ridge * (0.6 + 0.4 * np.abs(field))
    # Flat runway apron: smooth blend into a plane at the centre height.
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    th = math.radians(runway_heading_deg)
    dx, dy = (xx - cx) * res_m, (cy - yy) * res_m  # east, north metres
    along = dx * math.sin(th) + dy * math.cos(th)
    across = -dx * math.cos(th) + dy * math.sin(th)
    dist = np.hypot(np.maximum(np.abs(along) - 1500.0, 0.0), np.maximum(np.abs(across) - 100.0, 0.0))
    blend = np.clip(dist / 1200.0, 0.0, 1.0)
    blend = blend * blend * (3 - 2 * blend)
    flat = elev[int(round(cy)), int(round(cx))]
    elev = flat * (1 - blend) + elev * blend
    return elev.astype("float32")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, default=36.236)
    ap.add_argument("--lon", type=float, default=-115.034)
    ap.add_argument("--size-km", type=float, default=40.0)
    ap.add_argument("--res-m", type=float, default=30.0, help="pixel size in metres (min ~10 for 1/3 arc-second)")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("sample_dem.tif"))
    ap.add_argument("--procedural", action="store_true", help="skip the download, generate a synthetic DEM")
    args = ap.parse_args(argv)

    if not (-90 <= args.lat <= 90 and -180 <= args.lon <= 180):
        ap.error("lat/lon out of range")
    if not (1.0 <= args.size_km <= 200.0) or args.res_m < 1.0:
        ap.error("size-km must be 1..200 and res-m >= 1")

    bbox = bbox_for(args.lat, args.lon, args.size_km)
    source = "procedural"
    data: np.ndarray | None = None
    if not args.procedural:
        try:
            print(f"Downloading USGS 3DEP DEM bbox={tuple(round(v, 4) for v in bbox)} ...")
            data = download_3dep(bbox, args.res_m)
            source = "USGS 3DEP"
        except (urllib.error.URLError, OSError, ValueError, Exception) as exc:  # noqa: BLE001
            print(f"Download failed ({type(exc).__name__}: {exc}); using procedural fallback.", file=sys.stderr)
    if data is None:
        data = procedural_dem(bbox, args.res_m)
    _write_geotiff(args.out, data, bbox)
    print(f"Wrote {args.out} [{source}] {data.shape[1]}x{data.shape[0]} px, "
          f"elev {data.min():.0f}..{data.max():.0f} m, ~{args.res_m:.0f} m/px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
