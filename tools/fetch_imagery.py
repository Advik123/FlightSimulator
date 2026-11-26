"""Download public-domain aerial imagery for whatever DEM ``config.toml`` points at.

No API key. The image is the same geographic bounding box as the GeoTIFF, a few
thousand pixels on the long side, saved beside the DEM as ``<stem>_imagery.jpg``.
USGS NAIP is preferred; if that service paints a solid disk over the field, the
script tries USGS Imagery Only and then the public Esri World Imagery export.

Run this again after changing location or ``dem_path``:

    .venv\\Scripts\\python tools\\fetch_imagery.py
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f22sim.config import load_config
from f22sim.terrain import geographic_bounds, resolve_dem_path

log = logging.getLogger("fetch_imagery")

# USGS National Map first (no key). Both NAIP and Imagery Only redact some military
# airfields with a solid disk, so a public Esri World Imagery export is the fallback.
SOURCES = (
    {
        "name": "USGS NAIP Imagery (National Map ImageServer)",
        "url": "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage",
        "interpolation": True,
    },
    {
        "name": "USGS Imagery Only (National Map)",
        "url": "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/export",
        "interpolation": False,
    },
    {
        "name": "Esri World Imagery (public MapServer export, no key)",
        "url": "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export",
        "interpolation": False,
    },
)
MAX_PX_DEFAULT = 3072
MIN_PX = 256
USER_AGENT = "f22sim-fetch-imagery/1.0 (educational flight sim; public imagery)"


def pixel_size(west: float, south: float, east: float, north: float, max_px: int) -> tuple[int, int]:
    """Pixel dimensions with square ground samples, long side ``max_px``."""
    lat = (south + north) * 0.5
    width_m = max((east - west) * 111_320.0 * math.cos(math.radians(lat)), 1.0)
    height_m = max((north - south) * 111_132.0, 1.0)
    long_side = max(MIN_PX, min(int(max_px), 4096))
    if width_m >= height_m:
        width = long_side
        height = max(MIN_PX, int(round(long_side * height_m / width_m)))
    else:
        height = long_side
        width = max(MIN_PX, int(round(long_side * width_m / height_m)))
    return width - (width % 2), height - (height % 2)


def output_path(dem: Path) -> Path:
    return dem.with_name(dem.stem + "_imagery.jpg")


def _export_url(source: dict, bounds: tuple[float, float, float, float], size: tuple[int, int]) -> str:
    west, south, east, north = bounds
    query = {
        "bbox": f"{west:.8f},{south:.8f},{east:.8f},{north:.8f}",
        "bboxSR": "4326",
        "imageSR": "4326",
        "size": f"{size[0]},{size[1]}",
        "format": "jpg",
        "f": "image",
    }
    if source["interpolation"]:
        query["interpolation"] = "RSP_BilinearInterpolation"
    return source["url"] + "?" + urllib.parse.urlencode(query)


def _fetch(url: str, timeout: float) -> tuple[bytes, str]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
        ctype = response.headers.get("Content-Type", "")
    return body, ctype


def looks_redacted(samples: "object") -> bool:
    """True when the center samples are a near-solid black or white disk.

    USGS NAIP and Imagery Only paint that disk over some military fields
    (Edwards is one of them). A real playa is bright but not a flat 1.0 disk.
    """
    import numpy as np

    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 16 or values.shape[1] < 3:
        return False
    luma = values.mean(axis=1)
    # A flat disk covers a large share of the center. Real desert, even a dry lake,
    # is not >22% pure black or pure white in that window.
    black = float((luma < 0.06).mean())
    white = float((luma > 0.97).mean())
    return black > 0.22 or white > 0.22


def _center_samples(path: Path) -> list[tuple[float, float, float]]:
    from panda3d.core import Filename, PNMImage

    image = PNMImage()
    if not image.read(Filename.from_os_specific(str(path))):
        return []
    width, height = image.get_x_size(), image.get_y_size()
    x0, x1 = int(width * 0.32), int(width * 0.68)
    y0, y1 = int(height * 0.32), int(height * 0.68)
    step = max(1, (x1 - x0) // 28)
    return [
        (image.get_red(x, y), image.get_green(x, y), image.get_blue(x, y))
        for y in range(y0, y1, step)
        for x in range(x0, x1, step)
    ]


def download_imagery(
    bounds: tuple[float, float, float, float],
    dest: Path,
    max_px: int = MAX_PX_DEFAULT,
    timeout: float = 120.0,
) -> dict:
    """Try each public source until one returns a real JPEG. Overwrites ``dest``."""
    size = pixel_size(*bounds, max_px)
    errors: list[str] = []
    for source in SOURCES:
        url = _export_url(source, bounds, size)
        try:
            body, ctype = _fetch(url, timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{source['name']}: {exc}")
            log.warning("%s failed: %s", source["name"], exc)
            continue
        if "json" in ctype.lower() or body[:1] in (b"{", b"<") or not body.startswith(b"\xff\xd8"):
            errors.append(f"{source['name']}: not a JPEG ({ctype or 'unknown type'}, {len(body)} bytes)")
            log.warning("%s returned %s (%d bytes)", source["name"], ctype, len(body))
            continue
        if len(body) < 4096:
            errors.append(f"{source['name']}: image too small ({len(body)} bytes)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(body)
        try:
            redacted = looks_redacted(_center_samples(tmp))
        except Exception as exc:  # noqa: BLE001 - a mask check must not hide a good image
            log.warning("could not inspect %s for a redaction mask (%s)", source["name"], exc)
            redacted = False
        if redacted:
            tmp.unlink(missing_ok=True)
            errors.append(f"{source['name']}: solid redaction mask over the field")
            log.warning("%s redacts the center of this bbox; trying the next source", source["name"])
            continue
        tmp.replace(dest)
        return {"source": source["name"], "url": url, "bytes": len(body), "size": size, "path": dest}
    raise RuntimeError("no imagery source succeeded: " + "; ".join(errors))


def fetch_for_dem(dem: Path, max_px: int = MAX_PX_DEFAULT) -> dict:
    if not dem.is_file():
        raise FileNotFoundError(f"DEM not found: {dem}")
    bounds = geographic_bounds(dem)
    log.info("DEM %s bounds W %.5f S %.5f E %.5f N %.5f", dem, *bounds)
    return download_imagery(bounds, output_path(dem), max_px=max_px)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Download aerial imagery for the configured DEM.")
    parser.add_argument("--config", default=str(ROOT / "config.toml"), help="TOML config (reads location.dem_path)")
    parser.add_argument("--dem", default=None, help="GeoTIFF path (overrides config dem_path)")
    parser.add_argument("--max-px", type=int, default=MAX_PX_DEFAULT, help="long-side pixels (256..4096)")
    args = parser.parse_args(argv)
    try:
        if args.dem:
            dem = resolve_dem_path(args.dem)
        else:
            cfg = load_config(args.config)
            dem = resolve_dem_path(str(cfg["location"].get("dem_path", "data/sample_dem.tif")))
        saved = fetch_for_dem(dem, max_px=max(MIN_PX, min(args.max_px, 4096)))
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    print(f"IMAGERY: {saved['source']} -> {saved['path']} ({saved['size'][0]}x{saved['size'][1]}, {saved['bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
