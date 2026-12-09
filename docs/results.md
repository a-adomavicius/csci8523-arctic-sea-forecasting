# Using the saved results

The forecast results are too large for git (~10 GB). They are shared in two places:

- **Google Drive:** <!-- TODO: paste the shared folder link here --> `results/` folder, same layout as below
- **MSI:** `/projects/standard/csci8523/shared/adoma010/csci8523-arctic-sea-forecasting/results/`

Every file covers the same test set: **1,579 cells × 261 weekly start dates (2021-01-01 … 2025-12-26) ×
leads 1–48 days**. Each file can be used on its own: it holds the observations and baselines needed to
score the forecasts in it. None of the analysis below needs the raw OISST data.

## 1. Setup

1. Clone the repo (the helpers in `oisst/` and the notebooks are in git).
2. Download the Drive folder into the clone as `results/`, keeping its subfolders. You can also put it
   anywhere and link it: `ln -s /path/to/drive/results results`. `results/` is in `.gitignore`.
3. Python packages: `numpy pandas xarray netCDF4 matplotlib` (all in `requirements.txt`; no GPU or model
   libraries needed). On MSI, use the kernel "Python (arctic-forecast: Chronos + TTM)".

**Memory:** the Chronos-2 file is 7.8 GB on disk and ~17 GB loaded in full. On a laptop, open it lazily and
load only the variables and leads you need (§4). `notebooks/analysis_from_results.ipynb` loads everything,
so run it on MSI or on a machine with ≥ 48 GB RAM.

## 2. What's in the folder

| path | size | contents |
|---|---|---|
| `chronos2_zeroshot/chronos2_zeroshot_2021-2025_1579loc_261starts.nc` | 7.8 GB | Chronos-2 zero-shot quantile forecasts + all baselines |
| `ttm_zeroshot/ttm_zeroshot_2021-2025_1579loc_261starts.nc` | 1.3 GB | TTM zero-shot point forecasts + all baselines |
| `ttm_finetune/<experiment>_2021-2025_1579loc_261starts.nc` | ~0.1 GB each | fine-tuned TTM point forecasts (9 experiments) |
| `ttm_finetune/<experiment>_2021-2025_scores.csv` | small | each experiment's own score table |
| `ttm_finetune/models/<experiment>/<sst\|sic>/` | 44 MB total | fine-tuned TTM weights (`TinyTimeMixerForPrediction.from_pretrained`) |
| `analysis/*.executed.ipynb` | 6 MB | executed analysis and melt/freeze notebooks, with every figure |
| `analysis/*.csv` | small | score tables (below) |
| `*/executed/`, `*/logs/` | small | executed copies and Slurm logs of the runs that made the files |

Older `*_60starts.nc` (monthly) and `*_12starts.nc` (2025 only) files on MSI are superseded by the
weekly ones.

**Score tables in `analysis/`** (area-weighted, pooled over all cells and start dates of each group):
- `scores_2021-2025.csv`: RMSE, MAE, CRPS, skill vs persistence and climatology, CRPSS, by variable ×
  regime × lead (1, 7, 14, 30) × model, for zero-shot models and baselines.
- `crpss_by_year_2021-2025.csv`: CRPSS by test year.
- `sst_anomaly_crpss_2021-2025.csv`: raw vs anomaly SST forecasts and the anomaly baselines.
- `ttm_finetune_crpss_2021-2025.csv`: CRPSS of every fine-tuned TTM run and the zero-shot references, by
  regime and held-out sector.

If a table already answers your question, you don't need the `.nc` files at all.

## 3. Conventions

**Dimensions**

| dim | size | meaning |
|---|---|---|
| `loc` | 1,579 | evaluation cell (~100 km equal-area sample of ocean, 60–90°N) |
| `start` | 261 | first forecast day (weekly) |
| `lead` | 48 | 1 … 48; **lead 1 is the start date itself**, so target day = start + lead − 1 |
| `quantile` | 21 | 0.01, 0.05, 0.10, …, 0.95, 0.99 (probabilistic forecasts only) |

**Coordinates**
- `lat`, `lon` (loc).
- `weight` (loc): area weight. Always average with it (`oisst.baselines.wmean`).
- `regime` (loc, start): ice regime from the *previous* year's ice cover. "perennial ice" means SIC ≥ 15% on
  ≥ 95% of days, "open water" ≤ 5%, otherwise "seasonal ice".

**Values**
- **Units:** SST in °C, SIC as a fraction 0–1. Every forecast is in these units, including the anomaly runs:
  their climatology has already been added back.
- Forecasts are clipped to physical bounds (SST ≥ −1.8 °C, SIC in [0, 1]).
- **NaN** in `sic_obs` marks days with no ice data (~0.3%). Skip them when scoring; `wmean` does.

**Climatology** is rolling: for a start in year Y it uses Y−30 … Y−1 (e.g. 1991–2020 for 2021), all days
within ±7 calendar days (~450 samples). The mean is the point forecast, and 21 quantiles of those samples
are the probabilistic forecast. The anomaly is the value minus this mean.

**Scoring** (as in all notebooks):
- CRPS from the quantiles: `oisst.baselines.crps_quantiles`.
- For point forecasts, CRPS = MAE.
- CRPSS = 1 − CRPS / CRPS(climatology quantiles).

## 4. Variables

### In both zero-shot files

| variable | dims | description |
|---|---|---|
| `{sst,sic}_obs` | loc, start, lead | observed value on each target day |
| `{sst,sic}_persistence` | loc, start | last observed value before the start (same at every lead) |
| `{sst,sic}_climatology_mean` | loc, start, lead | rolling climatology mean |
| `{sst,sic}_climatology` | loc, start, quantile, lead | rolling climatology quantiles |
| `sst_anomaly_persistence` | loc, start, lead | climatology + last anomaly before the start |
| `sst_damped_persistence` | loc, start, lead | climatology + b_h × last anomaly (b_h fitted per cell, lead and start year on past data) |

The two files hold identical copies of these, as checked in `analysis_from_results.ipynb`.

### Chronos-2 file (quantile forecasts, dims loc, start, quantile, lead)

| variable | run |
|---|---|
| `{sst,sic}_chronos2_ctx512` | context 512 days, univariate |
| `{sst,sic}_chronos2_ctx8192` | context 8,192 days (~22 years), univariate (**the best model**) |
| `{sst,sic}_chronos2_ctx8192_joint` | context 8,192, SST and SIC forecast jointly |
| `sst_chronos2_{ctx512,ctx8192}_anomaly` | forecast on the SST anomaly, then climatology added back |

The median is `.sel(quantile=0.5)`.

### TTM zero-shot file (point forecasts, dims loc, start, lead)

| variable | run |
|---|---|
| `{sst,sic}_ttm_ctx512` | `512-48-ft-r2.1` (the daily-trained TTM) |
| `{sst,sic}_ttm_ctx1536` | `1536-96-r2` |
| `sst_ttm_{ctx512,ctx1536}_anomaly` | forecast on the SST anomaly, then climatology added back |

### Fine-tuned TTM files (point forecasts)

The fine-tuned files hold only the forecasts:
- `sst_forecast` and/or `sic_forecast` (loc, start, lead).
- The usual coordinates, plus `holdout` and `buffer` (loc): the cells held out from training in Test B
  runs, and the 200 km buffer around them.

Take observations and baselines from a zero-shot file; `loc`, `start` and `lead` match exactly.
`attrs["settings"]` is the JSON of every training setting, and `attrs[...val_mse...]` holds the 2020
validation loss before and after fine-tuning.

| experiment | trained on | target |
|---|---|---|
| `all-raw`, `all-anomaly` | all cells | raw / SST anomaly |
| `seasonal-raw`, `seasonal-anomaly` | seasonal-ice cells only | raw / SST anomaly |
| `openwater-raw`, `openwater-anomaly` | open-water cells only | raw / SST anomaly |
| `allbalanced-raw` | all cells, equal samples per regime | raw |
| `holdout-pacific-raw`, `holdout-pacific-anomaly` | all cells except the Pacific sector (150°E–120°W) and buffer | raw / SST anomaly |

All runs are head-only fine-tuning of `512-48-ft-r2.1` on windows from 1993–2019, with 2020 used for
validation. The anomaly runs are SST only. Design and findings: `docs/finetuning_plan.md`.

## 5. Recipes

Run from the repo root (or add it to `sys.path`).

**Score a model at a few leads without loading the whole file** (~0.2 GB, ~20 s):
```python
import numpy as np, xarray as xr
from oisst import baselines as Bl

ds = xr.open_dataset("results/chronos2_zeroshot/chronos2_zeroshot_2021-2025_1579loc_261starts.nc")
sub = ds[["sst_obs", "sst_chronos2_ctx8192", "sst_climatology"]].sel(lead=[7, 14, 30]).load()
q = sub["quantile"].values
crps_model = Bl.crps_quantiles(sub.sst_chronos2_ctx8192.values, sub.sst_obs.values, q)   # (loc, start, lead)
crps_clim = Bl.crps_quantiles(sub.sst_climatology.values, sub.sst_obs.values, q)
w = ds.weight.values
for name, m in {"all": np.ones(ds.sizes["loc"], bool), "seasonal ice": ds.regime.values == "seasonal ice"}.items():
    print(name, 1 - Bl.wmean(crps_model, m, w) / Bl.wmean(crps_clim, m, w))   # all: [0.58 0.45 0.30]
```
`m` selects what to pool. It is either (loc,), e.g. a region, or (loc, start), e.g. a regime, a season
(`ds.start.dt.month`) or a year.

**Score a fine-tuned run** (point forecast, so CRPS = absolute error):
```python
ft = xr.open_dataset("results/ttm_finetune/all-raw_2021-2025_1579loc_261starts.nc")
err = np.abs(ft.sic_forecast.sel(lead=[7, 14, 30]).values - ds.sic_obs.sel(lead=[7, 14, 30]).values)
clim = Bl.crps_quantiles(ds.sic_climatology.sel(lead=[7, 14, 30]).values, ds.sic_obs.sel(lead=[7, 14, 30]).values, q)
held_out = ft.holdout.values    # all False except in holdout-* runs
print(1 - Bl.wmean(err, np.ones(len(w), bool), w) / Bl.wmean(clim, np.ones(len(w), bool), w))
```

**One cell, one start: forecast fan vs observations:**
```python
i = int(np.argmin((ds.lat.values - 75) ** 2 + ((ds.lon.values - 200 + 180) % 360 - 180) ** 2))  # nearest to 75N, 160W
f = ds.isel(loc=i).sel(start="2024-06-07")
days = f.start.values + (f.lead.values - 1) * np.timedelta64(1, "D")
qf = f.sic_chronos2_ctx8192
import matplotlib.pyplot as plt
plt.fill_between(days, qf.sel(quantile=0.1), qf.sel(quantile=0.9), alpha=0.3, label="Chronos-2 10–90%")
plt.plot(days, qf.sel(quantile=0.5), label="Chronos-2 median")
plt.plot(days, f.sic_climatology_mean, label="climatology")
plt.plot(days, f.sic_obs, "k", label="observed"); plt.legend()
```

**Map a score per cell**: average over starts with `np.nanmean(crps, axis=1)` and scatter-plot it at
`ds.lon`, `ds.lat` on a polar projection (see the CRPSS maps in `analysis_from_results.ipynb`).

## 6. Notebooks that use these files

- `notebooks/analysis_from_results.ipynb`: every table and figure (pooled scores, by year, lead curves,
  by start date, CRPSS maps, coverage/PIT, anomaly comparison, fine-tuned TTM section). It reads only
  `results/`. With `N_STARTS = None` it picks the newest file. Its executed copy with all outputs is
  `results/analysis/analysis_from_results.weekly.executed.ipynb`.
- `notebooks/melt_freeze_exploration.ipynb`: ice retreat/advance timing, and errors around those events.
  It also reads the raw OISST data, so it runs on MSI only. Its executed copy is
  `results/analysis/melt_freeze_exploration.executed.ipynb`.

To regenerate any file, see "How to run" in `docs/implementation_plan.md`. Each run is a Slurm batch job on
MSI.
