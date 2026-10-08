# SST project — NOAA OI SST V2 High Resolution

Download and regionally subset the NOAA OISST v2.1 daily 0.25° dataset
([PSL page](https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.highres.html)).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

1. Edit `config.yaml`: region box, years, products.
2. Run the pipeline:

```powershell
.\.venv\Scripts\python.exe -m oisst run
```

For each year this downloads the global file (~450 MB), crops it to the region
into `data/subset/`, and deletes the global file (`delete_raw_after_subset`).
Static files (land mask, climatologies) are cropped once.

Open the per-year files as one dataset:

```python
import oisst
sst = oisst.open_product("sst.day.mean")   # lazy, all years
ice = oisst.open_product("icec.day.mean")
mask = oisst.open_static("lsmask.oisst")
```

`python -m oisst merge` (or `merge_after_run: true`) additionally writes a single
`data/processed/<product>.<region>.<start>-<end>.nc`. This doubles the disk usage.

- **Resumable**: rerun the same command after an interruption. Partial downloads
  continue, and finished years are skipped.
- **Stays current**: the current-year file is updated daily on the server. On
  rerun, a year is refetched only if the server copy is newer than your subset.
- Other commands: `download`, `subset`, `merge`, `list`. Options: `--years 1990 2000`,
  `--products sst.day.mean sst.day.anom`, `--keep-raw`.

Quick-look plot:

```powershell
.\.venv\Scripts\python.exe scripts\quicklook.py data\processed\<file>.nc
```

## Exploratory analysis

```powershell
.\.venv\Scripts\python.exe scripts\eda_missing.py    # missing-value audit
.\.venv\Scripts\python.exe scripts\eda_overview.py   # climatology, trends, sea ice
```

Figures and markdown summaries go to `reports/eda/`. The first run of each script
reads the full record (~10 min). Results are cached in `data/derived/`, so later
runs that only change plots take seconds. Pass `--recompute` after new data arrives.

Helpers in `oisst.analysis`: `sea_ice()` (open water set to 0, days with no
data left as NaN), `ocean_mask()`, `cell_area_km2()`, `area_mean()`,
`linear_trend()`, and `polar_axes()`/`polar_map()` for north-polar maps.

## Data notes

- Native grid: lat −89.875…89.875, lon 0.125…359.875 (0.25°). Outputs use
  −180…180 longitudes unless `lon_180: false`.
- Land/ice-free mask is already applied (land = NaN). Record starts 1981-09-01.
- Full 1982–present daily record is ~20 GB of global files.
