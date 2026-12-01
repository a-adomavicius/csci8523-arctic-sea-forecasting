# Fine-tuning plan: TTM and Chronos-2 on Arctic SST and sea ice

Status as of 2026-12-01. The plan was agreed with the project lead on 2026-12-01: the core plan, item 7,
one rotatable Test B region, train ≤ 2019 / validate 2020, same cells. The TTM core grid has been run;
Chronos-2 fine-tuning has not been built yet. See `docs/implementation_plan.md` for the project-wide
context, file map and how to run things.

## 1. Questions

1. Does fine-tuning on OISST history improve on zero-shot forecasts, and at which leads and regimes?
2. **Where to train**: does a model trained on seasonal-ice cells, open-water cells, or all cells do best,
   and does skill transfer between regimes?
3. **What to forecast**: raw SST, the SST anomaly (from the rolling climatology), or raw SST plus the
   climatology as a known-future covariate ("hybrid")?
4. **Generalisation (Test B)**: how much skill is lost on a region never seen in training?
5. **Seasonal emphasis**: where in the melt/freeze cycle are errors concentrated, and does oversampling
   those periods help?

## 2. Fixed protocol (all experiments)

| item | setting |
|---|---|
| cells | the 1,579 evaluation cells (~100 km equal-area sample, 60–90°N), `oisst.finetune.select_locations` |
| training windows | start ≥ 1993; context and 48-day horizon end by 2019-12-31 |
| validation | windows starting in 2020 whose horizon ends by 2020-12-31: early stopping and model selection only |
| test | 261 weekly starts, 2021-01-01 … 2025-12-26, leads 1–48 (identical to the zero-shot runs) |
| anomalies | each window uses the rolling 30-year climatology of its start year (±7-day window; shortened near the 1982 record start, hence training starts in 1993) |
| regimes | per cell and start year, from the previous year's ice cover (perennial ≥ 95% of days with SIC ≥ 15%, open water ≤ 5%, otherwise seasonal) |
| SIC gaps | NaN in targets (masked in the loss, excluded from scores), linearly interpolated in model inputs |
| scoring | area-weighted CRPS pooled over (cell, start); CRPSS vs the rolling climatology; point forecasts scored with MAE as CRPS |

No data from 2021 or later reaches training or model selection. The test-period climatology for a 2021
start is 1991–2020.

## 3. Experiment menu and status

| # | experiment | status |
|---|---|---|
| 1 | where to train: all / seasonal ice / open water / balanced | **done (TTM)** |
| 2 | target: raw vs anomaly (vs hybrid covariate) | **done for TTM raw/anomaly**; hybrid not started |
| 3 | joint SST+SIC (TTM `mix_channel`, Chronos 2-variate) | not started |
| 4 | adaptation: head-only vs full, LoRA vs full, data size (few-shot curve) | head-only done; rest not started |
| 5 | context length after fine-tuning (TTM 512 vs 1536; Chronos 2048 vs zero-shot 8192) | not started |
| 6 | Test B spatial holdout, rotatable sector + 200 km buffer | **Pacific done (TTM)**; other sectors not run |
| 7 | seasonal emphasis: exploration figures, then `MONTH_WEIGHTS` oversampling | **figures done**; oversampling not run |

Agreed core plan: (a) TTM #1 × #2 plus #6; (b) Chronos-2 LoRA on the best training set, raw vs anomaly
vs hybrid; (c) if time allows, #3 and the #4 learning curve. #7 was added.

## 4. Results so far (TTM, head-only fine-tuning, 2021–2025 weekly)

Settings: `512-48-ft-r2.1`, backbone frozen (247k trainable parameters), 400k training windows per
variable, one-cycle LR 1e-3, batch 512, early stopping on 2020 (patience 3, ≤ 20 epochs). Each run takes
6–11 minutes on an A100.

CRPSS vs climatology, all cells (higher is better):

| run | SST 7 d | SST 14 d | SST 30 d | SIC 7 d | SIC 14 d | SIC 30 d |
|---|---|---|---|---|---|---|
| zero-shot TTM raw | +0.28 | −0.01 | −0.31 | +0.04 | −0.37 | −0.70 |
| zero-shot TTM anomaly | +0.33 | +0.10 | −0.09 | – | – | – |
| `all-raw` | **+0.38** | **+0.16** | −0.07 | **+0.28** | −0.01 | −0.28 |
| `all-anomaly` | +0.35 | +0.16 | −0.06 | – | – | – |
| `seasonal-raw` | +0.38 | +0.17 | −0.06 | +0.24 | −0.04 | −0.35 |
| `openwater-raw` | +0.31 | +0.12 | −0.07 | −0.17 | −0.66 | −1.08 |
| `allbalanced-raw` | +0.36 | +0.16 | −0.06 | +0.26 | −0.04 | −0.37 |
| zero-shot Chronos-2 ctx8192 (weekly) | +0.58 | +0.45 | +0.30 | +0.51 | +0.34 | +0.19 |

Findings:
1. **Fine-tuning helps TTM substantially**, most at longer leads and for SIC. Validation MSE on 2020 fell
   30–45% in every run.
2. **Fine-tuned TTM remains well below zero-shot Chronos-2** and does not beat climatology at 30 days.
3. **Raw vs anomaly is a wash after fine-tuning.** The anomaly still helps open-water SST at 30 days
   (−0.04 vs −0.12) and hurts badly under perennial ice (+0.12 vs +0.42), where SST sits at the −1.8 °C
   floor. A hybrid (raw target + climatology covariate) would avoid that artefact.
4. **Train on all cells.** Regime specialists never beat the all-cell model, even on their own regime.
   Open-water-only training ruins SIC. Balanced sampling made no difference.
5. **Test B (Pacific held out)** on the Pacific cells, Test A vs Test B: SST 7 d +0.39 vs +0.37, SST 30 d
   −0.06 vs −0.07; SIC 7 d +0.19 vs +0.10, SIC 30 d −0.45 vs −0.51. SST skill transfers almost fully;
   SIC loses about half its 7-day skill on an unseen region.

From the melt/freeze exploration (`notebooks/melt_freeze_exploration.ipynb`):
- Every model's 7-day error peaks in the **week after** ice retreat and ice advance. At freeze-up,
  Chronos-2's SIC error (~0.28) is close to persistence's (~0.42). This is where most of the remaining
  error sits.
- In much of the seasonal-ice zone, retreat and advance dates vary by 15–30 days from year to year.
  Freeze-up is getting later by 5–15 days per decade in the Barents/Kara region.
- SST anomaly jumps exactly at ice retreat, a strong coupling that a joint SST+SIC model could use.

## 5. Next experiments (proposed, in priority order)

### 5.1 Chronos-2 LoRA fine-tuning (core plan step b), not built yet
- **Training set**: all cells (finding 4).
- **Runs**: `chr-lora-raw`, `chr-lora-anomaly`, `chr-lora-hybrid` (raw target + day-of-year climatology
  as a known-future covariate), each for SST (and SIC for raw/hybrid).
- **API**: `Chronos2Pipeline.fit(inputs, prediction_length=48, validation_inputs=..., finetune_mode="lora",
  context_length=2048, learning_rate=1e-5, num_steps=..., batch_size=...)`. `fit` takes whole series (one
  per cell, through 2019-12-31) and samples windows itself, so the training-years cut is enforced by
  truncating the series. Validation inputs are series extended through 2020. Build covariate inputs with
  `chronos.chronos2.preprocess.from_list_of_dicts`. At prediction, covariates go in `past_covariates`
  (context length) and `future_covariates` (48 days). Verify the exact format against those helpers
  before writing the training loop.
- **Anomaly target with fit**: the per-start-year anomaly can't be applied per window inside `fit`.
  Either fine-tune on series anomalised with one fixed training-period climatology (e.g. 1983–2019, an
  in-sample choice limited to training data) and evaluate with the rolling one, or write a small
  pre-windowed dataset. Decide when implementing; the first option is simpler.
- **Needs**: `peft` in the env (conda-forge; dry-run first, as with every env change). LoRA learning rate
  ~1e-5 (the Chronos docs' recommendation); start with ~2–5k steps.
- **Cost estimate**: training at context 2048 is likely 1–3 h per run on one A100. Evaluating 1,579 × 261
  forecasts takes ~10–20 min at context 2048. Context 8192 fine-tuning is probably too slow; compare
  fine-tuned 2048 against zero-shot 8192 instead.
- **Deliverables**: `notebooks/chronos2_finetune_arctic.ipynb` (same structure as the TTM one: settings
  cell tagged `parameters`, results to `results/chronos2_finetune/<EXPERIMENT>_2021-2025_1579loc_261starts.nc`
  with quantile forecasts), `scripts/run_chronos2_finetune.sbatch` + grid file, and a section in
  `analysis_from_results.ipynb`.

### 5.2 Cheap TTM follow-ups (~10 min each; add lines to `scripts/ttm_finetune_grid.jsonl`)
```json
{"EXPERIMENT": "all-raw-full", "FREEZE_BACKBONE": false, "LEARNING_RATE": 0.0003}
{"EXPERIMENT": "all-raw-ctx1536", "MODEL_REVISION": "1536-96-r2"}
{"EXPERIMENT": "all-raw-meltfreeze", "MONTH_WEIGHTS": {"5": 2, "6": 2, "7": 2, "10": 2, "11": 2, "12": 2}}
```
`MONTH_WEIGHTS` accepts string or integer month keys. The 1536 model has no frequency token; the
notebook handles this already. Choose the months from
the melt/freeze figures: errors peak about 0–10 days after retreat (mostly Jun–Aug) and advance
(mostly Oct–Dec, later in the Barents/Kara).

### 5.3 Joint SST+SIC (#3)
- TTM: `get_model(..., decoder_mode="mix_channel")` with both variables as channels
  (`notebooks/ttm_tutorials/ttm_channel_mix_finetuning.ipynb`). `WindowDataset` needs a 2-channel variant.
- Chronos-2: 2-variate target in `fit` (zero-shot joint ≈ univariate; fine-tuning may change that).

### 5.4 Test B rotation (#6)
For the best config, one line per sector:
`{"EXPERIMENT": "holdout-<sector>-raw", "HOLDOUT_SECTOR": "<pacific|canadian|atlantic|siberian>"}`.
Held-out cells: Pacific 444, Canadian 373, Atlantic 526, Siberian 236, each with a 60–70-cell buffer.
Custom sectors are accepted as `(lon_from, lon_to)`.

### 5.5 Learning curve (#4)
`TRAIN_WINDOWS` ∈ {20k, 100k, 400k, 1.6M} for `all-raw`. Gives the few-shot-style curve from the TTM paper.

## 6. Open decisions for the project lead
1. Whether TTM stays a main model after 5.2, or becomes a baseline/ablation (it trails zero-shot
   Chronos-2 clearly).
2. Anomaly handling for Chronos `fit` (fixed training climatology vs a custom dataset; see 5.1).
3. Whether to add atmospheric data (e.g. ERA5 2 m air temperature and winds) as covariates. This is the
   most promising route for the melt/freeze transitions (findings above), but it is outside OISST and
   needs a download pipeline.
4. Which Test B sectors to report: one or all four.
