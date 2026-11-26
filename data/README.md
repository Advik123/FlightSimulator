# Terrain data

| File | Coverage |
|---|---|
| `edwards_dem.tif` | ~80×80 km around Edwards AFB (KEDW) runway centre; USGS 3DEP, ~30 m/px (2667×2667) |
| `nellis_dem.tif` | Former `sample_dem.tif` — ~40×40 km Nellis AFB, NV |

All are single-band float32 GeoTIFF (EPSG:4326, metres MSL) read by `f22sim/terrain.py`.

## Change the flying location

```powershell
.venv\Scripts\python data\fetch_dem.py --lat <LAT> --lon <LON> --size-km 80 --res-m 30 --out data/edwards_dem.tif
```

Then set the origin and DEM in `config.toml` (see project `config.toml` for KEDW runway keys).

Options: `--res-m` (min ~10 for 1/3 arc-second), `--size-km` (1..200; ~100 km at 30 m may hit USGS server limits), `--out`, `--procedural` (offline fallback).

The DEM is read as-is for physics (`height_at`, bilinear, edge value outside). A level runway strip is blended into the heights around the origin (`runway = false` disables it).