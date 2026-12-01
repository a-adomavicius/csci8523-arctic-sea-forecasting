# SST project — NOAA OI SST V2 High Resolution

Download and regionally subset the NOAA OISST v2.1 daily 0.25° dataset
([PSL page](https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.highres.html)).

## Setup (Linux, conda)

```bash
git clone <repo-url> SST_project
cd SST_project
conda env create -f environment.yml      # creates the "sst" env from conda-forge
conda activate sst
```

All commands below assume the `sst` env is active and are run from the repository root.
To update the env after `environment.yml` changes: `conda env update -f environment.yml --prune`.

`data/` is not tracked by git, so a fresh clone has no data. Run the pipeline (below) first.

<details>
<summary>Without conda (venv + pip)</summary>

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
On Windows: `python -m venv .venv` then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`,
and use `.\.venv\Scripts\python.exe` in place of `python` below.
</details>

## Usage

1. Edit `config.yaml`: region box, years, products, and `paths` (relative paths are
   resolved from the repository root; set absolute paths to keep data on a scratch or
   project filesystem). Existing data already exists at /projects/standard/csci8523/shared/adoma010/csci8523-arctic-sea-forecasting/data/subset so the paths can be updated to the absolute path without needing to redownload and process the data (step 2 can be skipped).
2. Run the pipeline:

```bash
python -m oisst run
```

For each year this downloads the global file (~450 MB), crops it to the region
into `data/subset/`, and deletes the global file (`delete_raw_after_subset`).
Static files (land mask, climatologies) are cropped once.

The full 1982–present run takes hours. On a remote machine, run it so that it survives
a dropped SSH connection, e.g. inside `tmux`/`screen`, or:

```bash
nohup python -m oisst run > oisst_run.log 2>&1 &
tail -f oisst_run.log
```

On a cluster, run it on a node that has outbound internet access (often the login or
a data-transfer node, not compute nodes).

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

```bash
python scripts/quicklook.py data/processed/<file>.nc
```

## Forecast results

Zero-shot and fine-tuned forecasts (Chronos-2, TTM) and baselines for 2021–2025 are shared outside git
(~10 GB). See [docs/results.md](docs/results.md) for where to get them and how to use them, and
[docs/implementation_plan.md](docs/implementation_plan.md) for the project status.

## Exploratory analysis

```bash
python scripts/eda_missing.py    # missing-value audit
python scripts/eda_overview.py   # climatology, trends, sea ice
```

Figures and markdown summaries go to `reports/eda/`. The first run of each script
reads the full record (~10 min). Results are cached in `data/derived/`, so later
runs that only change plots take seconds. Pass `--recompute` after new data arrives.

Helpers in `oisst.analysis`: `sea_ice()` (open water set to 0, days with no
data left as NaN), `ocean_mask()`, `cell_area_km2()`, `area_mean()`,
`linear_trend()`, and `polar_axes()`/`polar_map()` for north-polar maps.

### Notebook

`notebooks/eda.ipynb` opens chosen years, products and a lat/lon box (set in its
parameters cell) and shows arrays (north at top), maps and box-mean time series.

The `sst` env includes `ipykernel`. To make it selectable as a kernel in JupyterLab or
JupyterHub (which usually run from a different env), register it once:

```bash
conda activate sst
python -m ipykernel install --user --name sst --display-name "Python (sst)"
```

Then choose **Python (sst)** as the notebook's kernel. In VS Code (including Remote-SSH),
pick the `sst` conda env as the kernel instead.

## Data notes

- Native grid: lat −89.875…89.875, lon 0.125…359.875 (0.25°). Outputs use
  −180…180 longitudes unless `lon_180: false`.
- Land/ice-free mask is already applied (land = NaN). Record starts 1981-09-01.
- Full 1982–present daily record is ~20 GB of global files.
