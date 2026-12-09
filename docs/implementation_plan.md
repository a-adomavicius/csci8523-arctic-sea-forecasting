# Implementation plan: Arctic SST and sea-ice forecasting with time-series foundation models

CSCI 8523 project. Status as of 2026-12-01. Read this first when resuming work, then
`docs/finetuning_plan.md` for the experiment design and results. This file lists what exists, the
conventions every piece of code follows, how to run things, what is next, and the pitfalls already hit.

## 1. Goal and current state

Forecast daily Arctic (60–90°N) sea-surface temperature (SST) and sea-ice concentration (SIC) 1–48 days
ahead from NOAA OISST v2.1 (0.25°, 1982–present) with time-series foundation models, compared with
persistence and climatology:
- **Chronos-2** (Amazon, 120M parameters, quantile forecasts, context up to 8192 days)
- **TinyTimeMixer / TTM** (IBM granite-tsfm, ~1M parameters, point forecasts, context 512 or 1536 days)

| stage | status |
|---|---|
| data download/subset (`oisst/`, `python -m oisst run`) | done; subsets in `data/subset/` (1982 to Oct 2026) |
| zero-shot Chronos-2 and TTM, 2021–2025, weekly starts | done |
| rolling-climatology, persistence, anomaly and damped-persistence baselines | done |
| analysis from saved results (`analysis_from_results.ipynb`) | done |
| melt/freeze exploration | done |
| TTM fine-tuning core grid (9 runs, incl. Test B Pacific) | done |
| Chronos-2 fine-tuning (LoRA) | **next**, not built |
| TTM follow-ups, joint SST+SIC, Test B rotation, learning curve | planned (`docs/finetuning_plan.md` §5) |
| report figures and write-up | not started |

### Headline results (2021–2025, 261 weekly starts, 1,579 cells, CRPSS vs rolling climatology, all cells)

| | SST 7 d | SST 30 d | SIC 7 d | SIC 30 d |
|---|---|---|---|---|
| persistence | +0.29 | −1.00 | +0.26 | −0.98 |
| zero-shot TTM ctx512 | +0.28 | −0.31 | +0.04 | −0.70 |
| fine-tuned TTM (`all-raw`) | +0.38 | −0.07 | +0.28 | −0.28 |
| zero-shot Chronos-2 ctx512 | +0.55 | +0.06 | +0.45 | −0.31 |
| **zero-shot Chronos-2 ctx8192** | **+0.58** | **+0.30** | **+0.51** | **+0.19** |

Main findings so far:
- Chronos-2 with its full 8192-day context is the strongest model, and the only one that beats
  climatology at every lead.
- The joint SST+SIC Chronos-2 run equals the univariate one.
- Forecasting the SST anomaly helps short-context models (Chronos ctx512, TTM) and is neutral at
  ctx8192.
- Fine-tuning helps TTM a lot, but not enough to reach zero-shot Chronos-2.
- Errors concentrate in the week after ice retreat and ice advance.

## 2. Environment and compute (MSI)

- **Conda env**: `/projects/standard/csci8523/shared/adoma010/envs/arctic-forecast`. Python 3.11, conda-forge
  `pytorch-gpu` 2.11 + `cuda-version` 12.9, transformers 5.24, chronos-forecasting 2.3.2, granite-tsfm 0.3.12,
  nbclient. Jupyter kernel "Python (arctic-forecast: Chronos + TTM)" (stored inside the env). Rebuild recipe
  and pin rationale: `/projects/standard/csci8523/shared/adoma010/envs/README.md` and `arctic-forecast.lock.yml`.
- **Model weights**: `HF_HOME=/projects/standard/csci8523/shared/adoma010/hf_cache` (set by the kernel and the
  batch scripts). Chronos-2, TTM `512-48-ft-r2.1` and `1536-96-r2` are cached; jobs run with
  `HF_HUB_OFFLINE=1`.
- **Nothing in `/users`**: the lead's home directory has a file quota. Put conda packages, pip caches, model
  downloads and envs in the project space. Set `CONDA_PKGS_DIRS` and `PIP_CACHE_DIR` to the project dir before
  installing anything, and dry-run env changes first.
- **GPUs**: run heavy work as Slurm batch jobs on A100s (`--partition=a100-4,a100-8,msigpu
  --gres=gpu:a100:1 --account=csci8523`). Don't use the shared interactive node aga42 for GPU work: it has
  no allocation, its GPUs are often full, and an earlier Chronos run hit CUDA OOM there. Avoid
  `interactive-gpu` for batch jobs (it can preempt others) and V100s (no bfloat16, which Chronos uses).
- **Slurm outages**: on 2026-12-01 `squeue`/`sacct` failed for ~1 h with authentication errors, and group
  names showed as numbers. Jobs kept running. Watch job logs rather than `squeue` when that happens.

## 3. Repository map

```
oisst/                      data access and shared code
  __init__.py               open_product("sst.day.mean"), open_static("lsmask.oisst")
  analysis.py               sea_ice() (SIC 0–1, open water = 0, no-data days NaN), ocean_mask(), plotting style/maps
  baselines.py              rolling climatology, anomalies, damping, CRPS, weighted means (used by TTM + analysis)
  finetune.py               cell selection, point loading, regimes per year, holdout sectors, training windows
notebooks/
  chronos2_zeroshot_arctic.ipynb   zero-shot Chronos-2 (ctx512, ctx8192, joint); single-cell explorer; anomaly experiment
  ttm_zeroshot_arctic.ipynb        zero-shot TTM (ctx512, ctx1536); tutorial-style section; anomaly experiment
  ttm_finetune_arctic.ipynb        one TTM fine-tuning experiment per run (settings cell tagged `parameters`)
  analysis_from_results.ipynb      all tables/figures from saved results only (no OISST reads, ~1–5 min)
  melt_freeze_exploration.ipynb    retreat/advance timing, trends, SST–ice coupling, errors around the events
  eda.ipynb, ttm_tutorials/, shihwen/   earlier EDA, IBM tutorials, a teammate's work
scripts/
  run_notebook.py                  headless notebook runner (nbclient); --param / --params-json overrides
  run_chronos2_zeroshot.sbatch     Chronos zero-shot (weekly: ~2 h, 128 GB)
  run_ttm_zeroshot.sbatch          TTM zero-shot (~8 min)
  run_ttm_finetune.sbatch          Slurm array over scripts/ttm_finetune_grid.jsonl (one JSON line per run)
results/                           NOT tracked by git; see §5
docs/                              this plan and the fine-tuning plan
```

The Chronos zero-shot notebook still has its own inline copies of the climatology functions. They are
verified identical to `oisst/baselines.py`: the analysis notebook checks that both results files have the
same observations and baselines. If you touch either, keep them in sync, or switch the Chronos notebook to
import `oisst.baselines`.

## 4. Conventions (all code follows these)

- **Cells**: `select_locations(ocean, lat, lon, 100)` gives 1,579 cells (~100 km equal-area; weight ≈ area
  represented). Showcase points (8 named seas) are extra cells used for plots only, never scored.
- **Forecast convention**: start date `d` is the first forecast day; the context ends on `d − 1`; lead 1 = `d`.
- **Test set**: 261 weekly starts, `pd.date_range("2021-01-01", "2025-12-31", freq="7D")`, leads 1–48.
  Monthly alternative: the 15th of each month (60 starts).
- **Rolling climatology**: a forecast starting in year Y uses the 30 complete years before Y
  (`clim_years_for(Y)`), each calendar day ±7 days (450 samples), Feb 29 → Feb 28. The window is keyed to the
  *start* year, not the target year. Point forecast = sample mean; probabilistic = the 21 Chronos quantile
  levels. Code asserts no sample falls on or after the start date.
- **Anomaly**: the value minus that same climatology mean, so anomaly = 0 *is* the climatology baseline.
  NOAA's `sst.day.anom` (1971–2000 baseline) is not used in the evaluation.
- **Regimes**: per (cell, start year) from the previous year's ice cover: perennial ice (SIC ≥ 15% on ≥ 95% of
  days), open water (≤ 5%), seasonal ice (otherwise). `regime` is a (loc, start) array.
- **SIC no-data days** (e.g. 2011-11-27/28, 2020-08-30/31, 2020-12-17..19, 2024-04-22..26): NaN in targets,
  baselines and scores; Chronos-2 takes NaN natively; TTM inputs are linearly interpolated.
- **Physical clipping**: SST ≥ −1.8 °C, SIC in [0, 1], applied to every quantile.
- **Scores**: area-weighted means pooled over (cell, start) pairs, ignoring NaN (`Bl.wmean`). RMSE is the
  square root of the pooled mean squared error. CRPS by trapezoid integration of the pinball loss over the 21
  quantile levels. A point forecast's CRPS is its MAE. Skill = 1 − score/score_reference. CRPSS uses the
  climatology as reference.
- **Splits for fine-tuning**: train windows start ≥ 1993 and end by 2019-12-31; validate on 2020; test
  2021–2025. Nothing from 2021+ is used for training or selection.

## 5. Results files (`results/`, not in git; ~12 GB)

Shared copy on Google Drive for teammates; `docs/results.md` describes every variable, the conventions and
how to score from the files without MSI.

| file | contents |
|---|---|
| `chronos2_zeroshot/chronos2_zeroshot_2021-2025_1579loc_261starts.nc` (8.3 GB) | `{sst,sic}_obs`, `_persistence`, `_climatology` (quantiles), `_climatology_mean`, `_chronos2_ctx512/ctx8192/ctx8192_joint` (quantiles), `sst_chronos2_ctx{512,8192}_anomaly`, `sst_anomaly_persistence`, `sst_damped_persistence`; coords lat/lon/weight/regime |
| `ttm_zeroshot/ttm_zeroshot_2021-2025_1579loc_261starts.nc` | same baselines; `{sst,sic}_ttm_ctx512/ctx1536`, `sst_ttm_ctx*_anomaly` (point) |
| `ttm_finetune/<EXPERIMENT>_2021-2025_1579loc_261starts.nc` | `{v}_forecast` + settings JSON, `holdout`/`buffer` masks; weights in `ttm_finetune/models/<EXPERIMENT>/<v>/` |
| `*/executed/*.ipynb` | executed notebooks with every output, one per batch job |
| `analysis/*.csv` | score tables exported by the analysis notebook |
| `*_60starts.nc`, `*_2025_*_12starts.nc` | earlier monthly / 2025-only runs (superseded; can be deleted) |

Load with `xr.load_dataset` (the weekly Chronos file needs ~17 GB of RAM; use `xr.open_dataset(...).sel(lead=[7])`
for subsets). Variable descriptions are in each variable's attrs.

## 6. How to run

From the repository root:
```bash
sbatch scripts/run_ttm_zeroshot.sbatch                                  # ~8 min
sbatch scripts/run_chronos2_zeroshot.sbatch                             # ~2 h; set --dependency=afterok:<ttm job> to include TTM columns
sbatch --array=0-8%4 scripts/run_ttm_finetune.sbatch                    # the grid in scripts/ttm_finetune_grid.jsonl
sbatch --array=0 scripts/run_ttm_finetune.sbatch - '{"EXPERIMENT": "x", "HOLDOUT_SECTOR": "atlantic"}'
squeue -u $USER;  tail -f results/<dir>/logs/<job>.out                 # one log line per notebook cell
# analysis (CPU, any node with ~32 GB RAM):
CUDA_VISIBLE_DEVICES= /projects/standard/csci8523/shared/adoma010/envs/arctic-forecast/bin/python \
    scripts/run_notebook.py notebooks/analysis_from_results.ipynb -o results/analysis/analysis_from_results.executed.ipynb
```
Batch jobs read the notebook as saved on disk when they start. Unsaved VS Code edits are not used, and
saving an older editor buffer over a newer file loses changes ("File: Revert File" reloads from disk).

## 7. Next work (phased)

**Phase A: housekeeping** (≤ 1 h)
- Add `results/` (or `results/**/*.nc` and `results/**/models/`) to `.gitignore`. `results/` holds ~12 GB and
  is untracked but not ignored, so `git add .` would try to commit it.
- Commit the new code: `oisst/baselines.py`, `oisst/finetune.py`, `scripts/*`, the new notebooks, `docs/`.
  The zero-shot notebooks and `config.yaml` also have uncommitted changes; check `git diff` first, since a
  teammate may share the repo.
- Delete superseded results (`*_60starts.nc`, `*_12starts.nc`) once the weekly ones are confirmed.

**Phase B: Chronos-2 LoRA fine-tuning** (core plan; spec in `docs/finetuning_plan.md` §5.1)
1. Add `peft` to the env (dry-run, project-space caches; check it doesn't change torch/transformers).
2. Write `notebooks/chronos2_finetune_arctic.ipynb` mirroring `ttm_finetune_arctic.ipynb`:
   - settings cell tagged `parameters` (EXPERIMENT, TARGET raw/anomaly/hybrid, VARIABLES, HOLDOUT_SECTOR,
     context 2048, LoRA LR 1e-5, steps, batch);
   - training series per cell through 2019-12-31; validation through 2020;
   - `pipeline.fit(..., finetune_mode="lora")`;
   - forecast the 261 weekly starts with quantiles;
   - score against the zero-shot Chronos file (obs, baselines, zero-shot ctx8192);
   - save `results/chronos2_finetune/<EXPERIMENT>_2021-2025_1579loc_261starts.nc` with `{v}_forecast`
     quantiles (loc, start, quantile, lead).
3. Smoke-test on CPU with tiny steps (as done for TTM), then `scripts/run_chronos2_finetune.sbatch` + grid.
4. Extend `analysis_from_results.ipynb` with a Chronos fine-tune section (CRPS from quantiles).
- Acceptance: three runs (raw, anomaly, hybrid) scored next to zero-shot ctx8192; a statement of whether
  LoRA at 2048 context beats zero-shot 8192.

**Phase C: TTM follow-ups** (`docs/finetuning_plan.md` §5.2–5.5): full fine-tune, ctx1536, melt/freeze
oversampling, Test B rotation, learning curve. Grid lines only, ~10 min per run.

**Phase D: joint SST+SIC** (§5.3): TTM `mix_channel` (needs a 2-channel `WindowDataset`), Chronos 2-variate.

**Phase E: report**: figures from `analysis_from_results.ipynb` and `melt_freeze_exploration.ipynb` (CRPSS
vs lead by regime, CRPSS maps, by-year table, error vs days from retreat/advance, Test B table); a methods
section built from §4 of this file.

**Optional, if time**: atmospheric covariates (ERA5 2 m temperature and winds) for the melt/freeze
transitions (step-by-step plan: `docs/era5_covariates_plan.md`); finer location sampling; ice-edge metrics for SIC (integrated ice-edge error, IIEE).

## 8. Pitfalls already hit (don't repeat)

- `pip install torch` from the PyTorch index loads the system `libstdc++` → numpy `GLIBCXX_3.4.29` error. Use
  conda-forge `pytorch-gpu`.
- `granite-tsfm 0.3.12` pins `torch>=2.10,<2.12`. MSI's A100 driver supports CUDA ≤ 13.0, so keep
  `cuda-version=12.9`.
- `mamba` in MSI's miniforge 24.3 is broken; use `conda` (libmamba solver).
- Don't install into `cartopy_env` (in `/users`); its torchvision breaks if torch is upgraded.
- The `get_model(freq="D")` frequency token is required by r2.1 TTMs only; r2 (1536) models must not get one
  (`ttm_forecast` checks `config.resolution_prefix_tuning`).
- Setting `MPLBACKEND=Agg` in batch jobs suppresses figures in executed notebooks; don't.
- JSON grid values are JSON (strings for dict keys, `null` for None). `oisst.finetune.sample_windows`
  accepts string month keys.
- The weekly Chronos results file is 8.3 GB; loading everything needs ~17 GB of RAM plus temporaries for CRPS.
