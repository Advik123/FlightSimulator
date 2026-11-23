# Terrain data

`sample_dem.tif` is a single-band float32 GeoTIFF (EPSG:4326, metres MSL) used by `f22sim/terrain.py`.
The committed sample covers ~40 x 40 km around Nellis AFB, NV (36.236, -115.034) at ~30 m/pixel
(1333 x 1333 px), downloaded from the USGS 3DEP ImageServer (public domain, no API key).

## Change the flying location

```powershell
.venv\Scripts\python data\fetch_dem.py --lat <LAT> --lon <LON> --size-km 40 --res-m 30 --out data/sample_dem.tif
```

Then set the same origin in `config.toml`:

```toml
[location]
name = "My field"
origin_lat = <LAT>
origin_lon = <LON>
dem_path = "data/sample_dem.tif"
# optional: runway_heading_deg = 32, runway_length_m = 3000, runway_width_m = 60, runway = true
```

Options: `--res-m` (min ~10 for 1/3 arc-second), `--size-km` (1..200), `--out`, `--procedural`
(skip the download). 3DEP covers the US (and parts of Canada/Mexico); elsewhere, or when offline, the
script writes a procedural fractal DEM with a flat runway strip at the centre instead. If the DEM file is
missing at runtime, `Terrain` generates the same procedural terrain in memory.

The DEM is read as-is for physics (`height_at`, bilinear, edge value outside). A level runway strip is
blended into the heights around the origin (`runway = false` disables it).
