# Plan: ERA5 weather covariates for the Arctic SST/SIC forecasts

Written 2026-12-08. Status: **steps 0–3 done; step 4 re-scoped on 2026-12-10 to T2m mean only, 1982 → Feb 2026 (see §0a).** Each step has a checkbox, a
"done when" test, and the file it creates, so progress can be ticked off and recapped.
Read `docs/implementation_plan.md` §4 first: the cells, start dates and scoring conventions there
apply here unchanged.

## 0a. Scope change (2026-12-10): one covariate, T2m mean. Report due 2026-12-19

Queue times at CDS (1–3.5 h per request, one request at a time) make the full 9-variable set
unrealistic before the report. **Proof of concept with a single covariate, daily-mean 2 m temperature,
downloaded as far back as OISST goes (1982).** Neighbouring-cell OISST SST (Step 6) is a second
covariate if time allows, since that data is already local.

- **Download order** (Slurm jobs 9415314 + follow-up 9415315, `--names t2m_mean --years ...`):
  2017, 2016, 2024–2021, Jan–Feb 2026 (completes 2016 → Feb 2026; ~7 requests, about ½–1 day), then
  2015 → 1982 one year at a time (34 requests, about 1½–4 more days). Already done: 2025, 2020, 2019, 2018.
  The other variables' 2025 files (u10, v10, t2m min/max) stay on disk but are not used.
- **Experiment**: Chronos-2 zero-shot SST, univariate vs. **SST + T2m**, at several context lengths as the
  T2m history grows. For a 2021-01-01 start, T2m from 2016 covers a 1,827-day context (ctx 512–1536
  fully covered); ctx 8192 needs T2m back to mid-1998, and until then the older part of the covariate is NaN
  (Chronos-2 accepts NaN). Both modes: (a) past-only T2m (honest) and (b) oracle future T2m (upper bound,
  `ORACLE_` files). Then, if time allows, fine-tuning with T2m, and neighbouring SST as a covariate.
- Steps 5–8 below still apply, restricted to `t2m_mean` (+ neighbour SST). The experiment grid in Step 7
  reduces to: E0 univariate, E2′ T2m past, E8′ T2m oracle, E6′ neighbour SST past, each at several
  context lengths; 60 monthly starts for the context sweep, 261 weekly starts for the final runs.

## 0. Recap in one paragraph (original plan, 2026-12-08)

We add daily ERA5 weather (2 m temperature mean/min/max, 10 m wind components, the four surface
heat-flux terms) and neighbouring-cell OISST SST as covariates for Chronos-2 at the same 1,579 cells.
We download ERA5's **post-processed daily statistics** (already daily, so no hourly download), one
request per (variable, statistic, year), crop each to 60–90°N, interpolate to the 1,579 OISST cell
centres right away, and keep only the small (loc, day) result. Then we run Chronos-2 two ways:
**(a) past-only covariates**, the honest forecast, and **(b) future ERA5 covariates**, labelled
everywhere as an *oracle / perfect-weather upper bound*. The gap between (b) and (a) estimates how
much a perfect weather forecast would be worth. The gap between (a) and the existing univariate
Chronos-2 run shows how much past weather alone adds.

## 1. Facts checked on 2026-12-08 (they drive the design)

| question | answer | source |
|---|---|---|
| Daily dataset | `derived-era5-single-levels-daily-statistics`, 1940 → 2026-12-02 (updated daily, ~6-day lag; last ~3 months are preliminary ERA5T) | CDS API process description |
| Request options | `product_type=reanalysis`, `variable` (list), `year` (**one per request**), `month`, `day` (lists), `daily_statistic` ∈ {daily_mean, daily_minimum, daily_maximum, daily_sum}, `time_zone` (use `utc+00:00`), `frequency` ∈ {1_hourly, 3_hourly, 6_hourly}, `area` [N, W, S, E] | same |
| All wanted variables present? | yes: `2m_temperature`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, `mean_surface_net_short_wave_radiation_flux`, `mean_surface_net_long_wave_radiation_flux`, `mean_surface_sensible_heat_flux`, `mean_surface_latent_heat_flux` (plus the accumulated `surface_net_solar_radiation` etc.). **No `10m_wind_speed`.** | same |
| Request size limit | cost ≈ 1 per (variable × day); limit 400 per request. 7 variables × 1 month = 217 OK; 7 variables × 1 year = 2,562 rejected; **1 variable × 1 year = 365/366 OK** | CDS costing API |
| Daily window for fluxes | accumulated and mean-rate variables are shifted 1 h so UTC day D = the hours ending 01…24 UTC, i.e. D 00:00 → D+1 00:00. Same UTC day as OISST. | ECMWF CKB "ERA5 family post-processed daily statistics documentation" |
| Output | netCDF only, in a zip, one file per variable. Computed on the fly at request time (not archived), so requests queue and take a while | same |
| Known issues | Nov 2026 fix to a 1-hour shift in some **clear-sky** mean-rate fluxes (not ones we use); Jul 2026 fix to the `*_since_previous_post_processing` max/min variables (not used: we take daily min/max of hourly `2m_temperature` instead) | same |
| Credentials | `~/.cdsapirc` already exists (new CDS endpoint). `cdsapi` is **not** installed in the `arctic-forecast` env | checked locally |

### Design decisions that follow

1. **One aggregation rule for every flux: the daily mean of the mean-rate (`mean_*_flux`) variables,
   in W m⁻².** This meets "mean or sum, consistently" without unit conversions: a daily *sum* of hourly
   accumulations (J m⁻²) would need dividing by 86,400 and is easy to get wrong. Always use
   `frequency=1_hourly`, since a 6-hourly sample of an hourly accumulation would cover only 4 of the 24 hours.
2. **Net surface heat flux = SW + LW + sensible + latent** (ECMWF convention: all positive downward,
   so the sum is the net flux *into* the surface). Keep the four terms too. Over ice it is the flux
   into the ice, not the ocean.
3. **Winds: daily mean u and v** (the vector-mean wind, which is what drives ice drift and Ekman
   transport). Daily-mean *speed* is not offered and |mean vector| underestimates it. That is acceptable
   because the turbulent heat fluxes already carry the speed effect.
4. **T2m min and max** are two extra requests per year, using `daily_minimum` / `daily_maximum` on hourly `2m_temperature`.
5. **Request unit = (variable, statistic, year)**, each under the cost limit and resumable on its own.
   **Window (changed 2026-12-09): 2016-01-01 → 2026-02-28.** 2016–2020 give five years of past
   weather as zero-shot context before the first 2021 starts (the user's priority), and Jan–Feb 2026
   covers the last start's (2025-12-26) 48-day leads for the oracle run. That is 9 × 11 = **99 requests**.
   **Order: variable first** (`download(by="variable")`): T2m mean, u10, v10, SW, LW, sensible,
   latent, then T2m min/max; within each variable 2020 → 2016, then 2025 → 2021, then 2026. Each
   covariate is usable for the whole window after 11 requests. Covariates are NaN before 2016 in the
   Chronos ctx8192 context; extend `era5.start` back (up to 1982, 405 requests) if longer history matters.
5b. **One request at a time (added 2026-12-09).** ECMWF's Oct 2026 "protection measures" notice asks
   for sequential requests, and users report accounts disabled for running 3–4 in parallel. The
   downloader runs one request at a time, pauses 10 s between requests, and stops on a "disabled" or
   licence error.
6. **Space: bilinear interpolation, which on these grids is exactly the mean of the 4 surrounding ERA5 nodes.**
   ERA5 nodes are on multiples of 0.25°; OISST centres are at .125, exactly halfway in both directions,
   so all four bilinear weights are 0.25. Nearest-neighbour would be a 4-way tie, so it is ill-defined
   here. Do it with explicit index arithmetic (with longitude wrap at ±180°), not `xr.interp`. Crop each
   download to the points **immediately**, then delete the box file.
7. **SIC as a covariate comes from OISST** (we have it), not ERA5's `sea_ice_cover`.

### Size and time estimates

- One box file (60–90°N, 121 × 1440 nodes, one variable-year) ≈ 255 MB uncompressed. It is deleted after cropping.
- Kept: 1,579 points × ~2,250 days × 4 bytes ≈ 14 MB per variable.
- Download time (measured 2026-12-09): **dominated by the CDS queue, which varies a lot.** Compute is
  ~15–18 min per variable-year and download ~1–2 min, but the queue took 3 min at midday, 77 min overnight
  and 3 h 11 min in the afternoon. Expect ~0.5–3.5 h per request, i.e. several days for all 99; the first
  covariate (T2m mean, 11 requests) should be complete in roughly ½–1½ days.

## 2. Steps

### Step 0: one-time setup (needs you: ~5 min)
- [x] **You:** log in at cds.climate.copernicus.eu → the dataset page *"ERA5 post-processed daily
      statistics on single levels"* → Download tab → accept the **CC-BY licence**. Without this, every
      request fails with "required licences not accepted".
- [x] Install `cdsapi` into the shared env with project-space caches (dry-run first, and check it does not touch torch/numpy):
      ```bash
      export PIP_CACHE_DIR=/projects/standard/csci8523/shared/adoma010/envs/.pip-cache
      ENV=/projects/standard/csci8523/shared/adoma010/envs/arctic-forecast
      $ENV/bin/pip install --dry-run "cdsapi>=0.7.2" && $ENV/bin/pip install "cdsapi>=0.7.2"
      ```
- **Done when:** `python -c "import cdsapi; cdsapi.Client()"` runs without error in the env.

### Step 1: freeze the 1,579 locations (~10 min)
- [x] Write `data/processed/locations_1579.csv` (loc, lat_idx, lon_idx, lat, lon, weight) from
      `oisst.finetune.select_locations(ocean, lat, lon, 100)`, in the same order the results files use.
      Every covariate file is indexed by this `loc`.
- **Done when:** 1,579 rows; lat/lon equal the `lat`/`lon` coords of
  `results/chronos2_zeroshot/chronos2_zeroshot_2021-2025_1579loc_261starts.nc` (assert in code).

### Step 2: one test request, then inspect (~30 min, mostly waiting)
- [x] Request `2m_temperature`, `daily_mean`, Jan 2020, area `[90, -180, 60, 180]`.
- [x] Inspect: variable short name (e.g. `t2m`), time coordinate name (`valid_time`?), longitude
      convention (−180…180, and whether both −180 and 180 are included), latitude order (90 → 60),
      units (K), and that the time stamp is 2020-01-01 00:00 for day 1.
- [x] Repeat for one flux (`mean_surface_net_short_wave_radiation_flux`) and check that it is 0 W m⁻² in January
      north of ~67°N (polar night) and in a sensible range (0–300 W m⁻²) in June.
- [x] Record the time per request (queue + compute + download).
- **Done when:** the short-name / coordinate mapping is written into `oisst/era5.py` (Step 3) and the
  per-request time is noted here: **28–55 s for a cached/1-month request, 267 s for an uncached 2-month flux request**.

### Step 3: code (~1–2 h)
New module `oisst/era5.py`, and a `era5:` block in `config.yaml` (dataset id, variables per statistic,
area, years, output paths `data/era5/raw`, `data/era5/points`).
- [x] `REQUESTS`: the 9 (variable, statistic) pairs:
      `daily_mean`: t2m, u10, v10, msnswrf, msnlwrf, msshf, mslhf; `daily_minimum`: t2m; `daily_maximum`: t2m.
- [x] `retrieve(var, stat, year, out_zip)`: one cdsapi request (all months, all days, `utc+00:00`, `1_hourly`).
- [x] `to_points(nc, locs)`: 4-node mean at each OISST centre (Decision 6), handling longitude wrap and
      the 89.875° row (between 89.75 and 90.0). Returns a float32 (loc, time) DataArray.
- [x] `scripts/download_era5.py`: loop over years (newest first) × 9 requests, **one at a time**.
      Skip if `data/era5/points/<var>_<stat>_<year>.nc` exists. Download the zip → unzip into its own
      fresh directory → `to_points` → write the points file → delete the zip and the box netCDF. Retry
      on failure; log one line per request.
- [x] `load_era5(variables, t_begin, t_end)`: merge the per-year points files into (loc, day) arrays,
      convert K → °C, and add derived `net_heat_flux` and `wind_speed_of_mean`
      (=|(ū, v̄)|; document that it is not the mean speed).
- [x] Test `to_points` with a synthetic field (e.g. a linear function of lat/lon, plus a field that is
      discontinuous at 180°), where the exact interpolated answer is known.
- **Done when:** the test passes and one full year (2020, all 9 requests) has run end-to-end.

### Step 4: bulk download (unattended; hours to ~1 day)
- [x] Run as a **Slurm job** (MSI compute nodes have outbound internet; csci8523 allocation), not on
      aga42: nohup died with a Claude session and tmux died in a node reboot. From the repo root:
      `sbatch scripts/run_era5_download.sbatch; sbatch scripts/run_era5_download.sbatch`
      (the second waits as a singleton and resumes if the first times out or its node fails).
      Watch: `squeue -u $USER -n era5-download`, `tail data/era5/download.log`. Cancel: `scancel -n era5-download`.
      and check progress with `$ENV/bin/python scripts/download_era5.py --list`.
- [ ] Order: variable first; years 2020 → 2016, 2025 → 2021, Jan–Feb 2026 (see Decision 5).
- [ ] ERA5T caveat: data after ~Sep 2026 is preliminary. Optionally re-fetch 2026 later; it does not
      affect the 2021–2025 test set.
- **Done when:** 99 points files exist (`ls data/era5/points | wc -l`), the log has no unresolved failures,
  and `load_era5` returns a continuous daily axis 2016-01-01 → 2026-02-28 with no NaN.

### Step 5: sanity checks (~1 h; add as a section of a new `notebooks/era5_covariates_eda.ipynb`)
- [ ] Time series at a few showcase cells: T2m vs OISST SST (in open water T2m tracks SST in summer and is far colder
      in winter), the net SW seasonal cycle, and T2m min ≤ mean ≤ max everywhere.
- [ ] Lagged correlation of each covariate with SST and SIC anomalies (by regime): which lead/lag carries
      signal? This shows early on whether past-only covariates can help at all.
- [ ] Day-alignment check: cross-correlation of T2m and OISST SST anomalies in open water should peak
      at lag 0 to +a few days (SST lagging), never at −1. A peak at −1 would indicate a day misalignment.
- **Done when:** plots look physical; any alignment issue is resolved before modelling.

### Step 6: neighbouring-cell SST (OISST; ~1 h)
- [x] For each of the 1,579 cells, take the OISST cells about 100 km N, S, E and W (one `lat_step` / `lon_step`
      as in `select_locations`). Cells of 0.25° are nearly identical to the centre, so they add almost nothing.
      Use NaN where a neighbour is land (Chronos-2 accepts NaN). Use as **past-only** only:
      their future values are observations, so feeding them in would also be an oracle.
      **Built 2026-12-10:** `oisst/covariates.py` + `scripts/build_neighbour_sst.py` →
      `data/processed/neighbour_sst_1579loc.nc` (loc, direction, time; coords neighbour lat/lon, distance_km,
      status ocean/land/outside subset). N/S neighbours 111 km, E/W 94–105 km; ocean neighbours
      N 1422, S 1302, E 1413, W 1413 of 1579 (the rest land or outside 60–90°N).
- **Done when:** the file exists, and the share of land (NaN) neighbours by region has been reviewed.

### Step 7: Chronos-2 with covariates (code ~2–3 h, runs on A100)

**Built 2026-12-10 (re-scoped version):** `notebooks/chronos2_covariates_arctic.ipynb` +
`scripts/run_chronos2_covariates.sbatch`. Runs `univariate`, `t2m-past`, `ORACLE-t2m`, `nbr-past`,
`t2m+nbr-past` at each of `CONTEXTS` (default 512/2048/8192) on every 4th weekly start (66; `STARTS_EVERY=1` for all
261). Obs, climatology quantiles, regimes and weights come from the zero-shot results file, so scores are
comparable. Inputs go to Chronos-2 as `PreparedInput` (rows: target, past-only covariates, known-future
covariates). Checks in the notebook: observations equal the results file; univariate ctx512/8192 reproduce the
zero-shot file; a **leakage guard** (past-only forecasts unchanged when every covariate value from the start
date on is replaced by noise; tested on CPU 2026-12-10); T2m coverage table per context. Output: CRPS per
(cell, start, lead) and q0.1/0.5/0.9 per run, scores CSV, bootstrap CIs over start dates. Note: an all-NaN
covariate is not identical to no covariate in Chronos-2, so read the coverage table.

The original design for this step follows.
New notebook `notebooks/chronos2_covariates_arctic.ipynb`, built like `ttm_finetune_arctic.ipynb` (a settings cell
tagged `parameters`, run with `scripts/run_notebook.py --params-json`, plus a Slurm array over a JSONL grid).
- Settings: `EXPERIMENT`, `TARGETS` (sst, sic), `COVARIATES` (list of groups), `COVARIATE_MODE`
  ∈ {`past`, `oracle`, `climatology`}, `STARTS` (monthly 60 for ablations, weekly 261 for finals),
  `CONTEXT=8192`.
- Chronos-2 call per task: `{"target": y[:d], "past_covariates": {name: x[:d]}}` for `past`. For
  `oracle`, also `"future_covariates": {name: x[d:d+48]}` with the **true ERA5** values for leads 1–48.
  Chronos-2 normalises each series itself, so raw units are fine.
- Leakage guards (asserts in the notebook):
  - in `past` mode no covariate index ≥ d is ever sliced; a test that **shuffles the future covariate
    values must leave `past` forecasts bit-identical**;
  - `oracle` outputs are saved with the file-name prefix `ORACLE_` and the attribute
    `forecast_type = "oracle: true future ERA5 weather; upper bound, not a forecast"`; the analysis tables
    print them in a separate block.
- Output: `results/chronos2_covariates/<EXPERIMENT>_2021-2025_1579loc_<n>starts.nc` with `{v}_forecast`
  quantiles (loc, start, quantile, lead). Obs and baselines are read from the zero-shot file, not
  recomputed.
- Cost: each extra covariate is another series in the group, so runtime grows about linearly. Measured
  ctx8192 speed is ~200–370 series/s, so 8 covariates on the weekly set take ~3–4 h per target. Do
  ablations on the 60 monthly starts.

**Experiment grid** (all Chronos-2 ctx8192):

| id | covariates | mode | starts | question |
|---|---|---|---|---|
| E0 | none | — | existing file | reference (already have) |
| E1 | other target (SIC for SST, SST for SIC) | past | 60 | does the cross-variable help as a covariate (vs the joint run, which didn't)? |
| E2 | T2m mean/min/max | past | 60 | value of past air temperature |
| E3 | u10, v10 | past | 60 | value of past winds |
| E4 | 4 flux terms + net | past | 60 | value of past fluxes |
| E5 | all ERA5 + E1 | past | 60 | combined honest set |
| E6 | E5 + neighbour SST | past | 60 | does spatial context add? |
| **E7** | best honest set | **past** | 261 | **final honest forecast (a)** |
| **E8** | same as E7, ERA5 part | **oracle** | 261 | **perfect-weather upper bound (b)** |
| E9 (opt.) | same as E7, ERA5 future = rolling climatology of the covariate | climatology | 60 | does knowing the covariate's seasonal cycle alone help? (honest) |

- **Done when:** E7 and E8 finish and their files load in the analysis notebook.

### Step 8: analysis (~2 h; new section in `analysis_from_results.ipynb`)
- [ ] CRPSS vs climatology by lead and regime for E0, E7 and E8 (E8 in a clearly separated "oracle"
      row/colour, dashed line).
- [ ] **Value of weather information** = CRPS(E7) − CRPS(E8) by lead, regime and season, especially
      around ice retreat and advance (`melt_freeze_exploration.ipynb` event dates).
- [ ] Value of past weather = E0 vs E7, with a paired (cell, start) bootstrap CI.
- [ ] Ablation table E1–E6 (monthly starts) vs E0 on the same 60 starts.
- **Done when:** one figure and one table summarise (a), (b) and the gap, ready for the report.

### Later / optional
- TTM with exogenous channels (only possible after fine-tuning: `exogenous_channel_indices` plus
  decoder channel mixing; zero-shot TTM ignores covariates).
- More variables if the lagged correlations suggest them: `mean_sea_level_pressure`,
  `2m_dewpoint_temperature`, `total_cloud_cover`, `mean_surface_downward_long_wave_radiation_flux`.
- Upwind neighbours (direction chosen from the daily wind) instead of fixed N/S/E/W.

## 3. Files this plan creates

```
config.yaml                         + era5: block
oisst/era5.py                       retrieve, to_points, load_era5, REQUESTS
scripts/download_era5.py            resumable bulk download (newest year first)
data/processed/locations_1579.csv   frozen cell list
data/era5/points/*.nc               99 per-(var, stat, year) point files + neighbour_sst  (not in git)
data/era5/download.log
notebooks/era5_covariates_eda.ipynb sanity checks + lagged correlations
notebooks/chronos2_covariates_arctic.ipynb, scripts/run_chronos2_covariates.sbatch, scripts/chronos2_covariates_grid.jsonl
results/chronos2_covariates/*.nc    (oracle runs prefixed ORACLE_)
```

## 4. Progress log

| date | step | note |
|---|---|---|
| 2026-12-08 | plan | written; facts in §1 checked against the CDS API and ECMWF docs |
| 2026-12-09 | 0 | `cdsapi` 0.7.7 installed in `arctic-forecast` (+ ecmwf-datastores-client, multiurl, pytz; torch/numpy untouched). Licence OK. |
| 2026-12-09 | 1 | `data/processed/locations_1579.csv` written; lat/lon/weight identical to the Chronos results file. |
| 2026-12-09 | 2 | Single-variable downloads are a bare netCDF (not a zip): var `t2m` / `avg_snswrf`, coord `valid_time` (00:00 stamps), lat 90→60 (121), lon −180…179.75 (1440). Net SW ≈ 0 north of 70°N in Jan, Jun mean 134 W m⁻². Invalid days (Jun 31) are silently dropped. Env has no h5py: open with `engine="netcdf4"`. |
| 2026-12-09 | 2b | ECMWF protection notice: requests must be sequential. Window narrowed to 2020-01-01 → 2026-02-28 (63 requests) for the 2021–2025 test. |
| 2026-12-09 | 3 | `oisst/era5.py`, `scripts/download_era5.py`, `era5:` block in `config.yaml`. `to_points` tested: linear fields exact, ±180° wrap, real file equals the 4-node mean. First file `t2m_mean.2025.nc` (365 × 1579): Jan T2m 0 °C open water / −25 °C perennial ice. |
| 2026-12-09 | 4 | started 00:11 CST on aga42: `setsid nohup python scripts/download_era5.py > data/era5/download.log`. Progress: `python scripts/download_era5.py --list`. |

| 2026-12-09 | 4 | The nohup job died with the previous Claude session after 1/63 files (no error in the log). The 2nd request (t2m_min 2025) still ran at CDS: **77 min queued + 14 min compute**. Restarted 12:04 in `tmux` (session `era5`; `tmux attach -t era5`). Identical requests come back from the CDS cache in seconds, so restarting loses no work. |
| 2026-12-09 | 4 | Uncached request timing at midday: t2m_max 2025 took 1,205 s (~3 min queue, ~15 min compute, ~1.5 min download). At ~20 min per request, the 60 remaining should finish around 08:00–09:00 on 2026-12-10. |
| 2026-12-09 | 4 | Afternoon queue: u10_mean 2025 took 3.5 h (3 h 11 min queued, 18 min compute). **The user prioritised pre-2021 context: window extended to start 2016-01-01 (99 requests), order switched to variable-first** with 2020 → 2016 first. `data/era5/handover.sh` (tmux `era5-next`) waits for the in-flight v10_mean 2025, stops the old job, and restarts as tmux `era5`. 5 files done before the switch (2025: t2m mean/min/max, u10, v10). |
| 2026-12-10 | 4 | aga42 rebooted at 00:28 and killed the tmux job after 6/99 files; the in-flight t2m_mean 2019 request finished at CDS anyway and came back from the cache on restart (7/99). Moved to Slurm: `scripts/run_era5_download.sbatch` (msismall/agsmall/amdsmall, 1 CPU, 4 days, `--dependency=singleton`, `--requeue`); jobs 9412423 (running on acn55) + 9412425 (follow-up). New guard `era5.wait_until_idle()`: before its first request the downloader waits until no CDS request of this account is queued or running. |
| 2026-12-10 | 4 | **Re-scoped by the user: T2m mean only, back to 1982** (report due 2026-12-19). Cancelled 9412423/9412425; `config.yaml` era5.start → 1982-01-01; resubmitted as 9415314 (running on acn26) + 9415315 with an explicit year order (2017, 2016, 2024–2021, 2026, then 2015 → 1982; 41 requests). |
| 2026-12-10 | 6–7 | Neighbour SST (`oisst/covariates.py`, `scripts/build_neighbour_sst.py`) and `notebooks/chronos2_covariates_arctic.ipynb` + `scripts/run_chronos2_covariates.sbatch` written. CPU test of the Chronos-2 covariate path: past-only invariant to future values (exact), oracle uses them, NaN covariates accepted. |

| 2026-12-10 | 7 | Neighbour file built (102 s; 172 MB). CPU smoke test (40 cells, 3 starts, ctx 512/2048, all 5 runs) passed: leakage guard exact (max change 0), oracle uses its future values, univariate ctx512 CRPS 0.2703 vs 0.2713 in the zero-shot file (CPU fp32 vs GPU bf16). First guard version had a test bug (probe cells sampled with replacement, so one task's noise fell inside another's context); fixed by probing distinct cells. Submitted **job 9419544: neighbour-SST sweep** (univariate + nbr-past, ctx 512/2048/8192, 66 starts). T2m sweep waits until T2m covers 2016 → Feb 2026 (2021–2024 still missing). |
| 2026-12-16 | 4 | T2m complete 1994-01-01 → 2026-02-28 (33/45 files, no NaN); 1993 → 1982 still downloading (job 9415315). Every context up to 8192 is 100% covered for all 261 weekly starts, incl. the oracle's 48 future days. |
| 2026-12-16 | 7 | Submitted **job 10194817: `t2m-nbr-ctx-sweep`**: univariate, t2m-past, ORACLE-t2m, nbr-past, t2m+nbr-past × ctx 512/1024/2048/4096/8192, 66 starts (every 4th week). Estimated ~3 h from the neighbour sweep's timings. Next: the T2m runs on all 261 weekly starts. Caveat for the write-up: ERA5 is run with prescribed observed SST and sea ice, so future T2m over water also carries some future-SST information; ORACLE is an upper bound, not purely the value of weather. |
| 2026-12-16 | 8 | New section "Chronos-2 with covariates (SST)" in `notebooks/analysis_from_results.ipynb`: reads the newest `results/chronos2_covariates/*_1579loc_*starts.nc` (or `COV_EXPERIMENT`), scores on that file's own starts; CRPSS vs context length, CRPS reduction with 56-day block-bootstrap intervals, oracle gap, season table, maps, 80% coverage; CSVs `results/analysis/covariates_*.csv`. Tested on the neighbour-SST file (matches the job's score table) and on a synthetic 5-run × 5-context file with known effects. Job 10194817 started 13:54 and passed the leakage guard. |
| 2026-12-16 | 8 | **Job 10194817 finished (3 h 1 min); analysis section run on it** (66 starts, all cells; scores match the job's table to 7e-10; univariate ctx512/8192 = zero-shot file). CRPS reduction vs univariate at 30 d, ctx 512 / 2048 / 8192: t2m-past +7.4 / +1.2 / −0.1% (last one not distinguishable from 0), nbr-past +3.7 / +1.6 / +1.1%, t2m+nbr-past +8.2 / +2.5 / +1.5%. At 48 d t2m-past is slightly worse than univariate at ctx4096 (−0.6%) and ctx8192 (−0.9%). ORACLE-t2m vs t2m-past at 30 d: +14.8 / +14.1 / +8.5%. Skill peaks at about ctx2048 for 14–48 d leads. Caveat: context length compared on the 2021–2025 test period itself, so do not present ctx2048 as tuned out of sample. |
| 2026-12-18 | 7 | Submitted the final weekly runs (all 261 starts, all 5 runs, all 21 quantiles saved) as two jobs, because results are written only at the end: **10586341** `final-weekly-ctx2048` (~1.6 h) and **10586342** `final-weekly-ctx8192` (~6 h). Combine the two files before the final analysis. |
| 2026-12-18 | – | **Chronos-2 LoRA fine-tuning with past T2m**: `peft` 0.22.0 added to the arctic-forecast env (nothing else changed); new `notebooks/chronos2_finetune_arctic.ipynb` + `scripts/run_chronos2_finetune.sbatch`. Train 1994–2019, validate on 12 starts in 2020 (checkpoint choice only), test on the 261 weekly starts; ctx 2048, 5,000 steps × 128 windows, LR 1e-5, identical training windows for both models. GPU smoke test passed (job 10591067; 0.6 s/step, 33 GB GPU memory, leakage check 0). Submitted **10591598** `ft-t2m` and **10591599** `ft-univariate` (control). One setting only, so a null result does not show that fine-tuning can't help. |
| 2026-12-18 | 8 | **Job 10586341 (`final-weekly-ctx2048`, 261 starts) finished**; scores match the analysis section to 3e-10. 30-day CRPSS vs climatology, all cells: univariate 0.311, t2m-past 0.319, nbr-past 0.322, t2m+nbr-past 0.328, ORACLE-t2m 0.415. CRPS reduction vs univariate at 30 d [95% interval]: t2m-past +1.1% [0.6, 1.5], nbr-past +1.6% [1.0, 2.0], t2m+nbr-past +2.4% [1.7, 2.9]; ORACLE-t2m vs t2m-past +14.1% [11.7, 16.0]. Same conclusions as the 66-start sweep. |
| 2026-12-18 | – | **Fine-tuning finished** (10591598 `ft-t2m` 73 min, 10591599 `ft-univariate` 32 min); compared with `scripts/compare_chronos2_finetune.py` (tables and figure in `results/chronos2_finetune/`). CRPSS at 7/14/30/48 d, all cells: fine-tuned 0.587/0.466/0.339/0.281, fine-tuned + T2m 0.592/0.470/0.342/0.284, zero-shot 0.584/0.456/0.311/0.242. CRPS reduction at 30 d: fine-tuning +4.0% [1.9, 5.7] (SST only), +3.4% [1.6, 5.0] (with T2m); T2m within the fine-tuned models +0.5% [0.2, 0.9]. Costs: 1-day CRPS 1.7–2.7% worse; intervals too narrow (80% interval covers 73% / 72% at 30 d vs 76% / 80% zero-shot). Gain at 30 d is under 1% in 2021 and 3–6% in 2022–2025. |
