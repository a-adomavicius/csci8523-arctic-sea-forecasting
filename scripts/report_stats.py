"""Rebuild the tables and 95% intervals in docs/report_results_draft.md from the saved results files.

    python scripts/report_stats.py            # CPU only, about 1.5 min; run from anywhere

Reads the weekly (261-start) files in results/ plus the score tables written by earlier analyses (see "From saved
score tables" below). Writes to results/analysis/:
  report_tables.md       Tables 1-9, as they appear in the draft
  report_intervals.csv   error reduction of one forecast relative to another, with 95% intervals; with climatology as
                         the reference and CRPS as the metric, the reduction is the CRPSS
  report_extra.csv       share of the area where each model beats climatology; CRPSS by latitude band, and by sector
                         within seasonal ice

Not computed here: the ice retreat/advance numbers (notebooks/melt_freeze_exploration.ipynb), interval coverage of the
zero-shot runs (notebooks/analysis_from_results.ipynb), the fine-tuned Chronos-2 comparison
(scripts/compare_chronos2_finetune.py), the choice of climatology (notebooks/climatology_variants.ipynb), and the
held-out-region test (results/analysis/ttm_finetune_crpss_2021-2025.csv).

Scores are area-weighted means over (cell, start), summed in float64. `oisst.baselines.wmean` sums in float32, so the raw
CRPS and MAE in the older score tables are about 0.2-0.3% lower; skill scores agree to about 0.001.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oisst import baselines as Bl
from oisst.finetune import REGIMES, SECTORS, in_sector

RES, OUT = ROOT / "results", ROOT / "results" / "analysis"
TAG = "2021-2025_1579loc_261starts.nc"
LEADS = [1, 7, 14, 30, 48]
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
N_BOOT, BLOCK = 2000, 8                                    # 8 weekly starts = 56 days > the 48-day horizon
NAMES = {"persistence": "Persistence", "damped": "Damped anomaly persistence",
         "ttm512": "TTM, zero-shot (512 d)", "ttm1536": "TTM, zero-shot (1536 d)",
         "ttm_ft": "TTM, fine-tuned", "ttm_ft_anomaly": "TTM, fine-tuned on anomaly",
         "chr512": "Chronos-2, zero-shot (512 d)", "chr8192": "Chronos-2, zero-shot (8192 d)",
         "chr8192_joint": "Chronos-2, joint SST+SIC (8192 d)"}


# ---------------------------------------------------------------- errors per (cell, start, lead), one process per part
def quantile_mean(qf, q):
    """Mean of a quantile forecast (cell, start, quantile, lead); the tails take the outermost quantiles."""
    tw = np.zeros(len(q))
    tw[:-1] += np.diff(q) / 2
    tw[1:] += np.diff(q) / 2
    tw[0] += q[0]
    tw[-1] += 1 - q[-1]
    return np.einsum("lsqh,q->lsh", qf, tw)


def errors(part):
    """{(metric, variable, forecast): (cell, start, lead)} for metric crps / ae / se. part: sst, sic or covariates."""
    E = {}
    if part == "covariates":                               # their CRPS was saved when the runs were made (SST only)
        for ctx in (2048, 8192):
            d = xr.open_dataset(RES / "chronos2_covariates" / f"final-weekly-ctx{ctx}_{TAG}")
            for r in ("univariate", "t2m_past", "nbr_past", "t2m_nbr_past", "ORACLE_t2m"):
                E["crps", "sst", f"{r}_{ctx}"] = d[f"sst_crps_{r}_ctx{ctx}"].sel(lead=LEADS).values
        return E
    v = part
    chr_ = xr.open_dataset(RES / "chronos2_zeroshot" / f"chronos2_zeroshot_{TAG}")
    ttm = xr.open_dataset(RES / "ttm_zeroshot" / f"ttm_zeroshot_{TAG}")
    q, get = chr_["quantile"].values, lambda d, name: d[name].sel(lead=LEADS).values
    obs = get(chr_, f"{v}_obs")

    def point(name, f):
        E["ae", v, name], E["se", v, name] = np.abs(f - obs), (f - obs) ** 2

    def add_point(name, f):
        point(name, f)
        E["crps", v, name] = E["ae", v, name]              # the CRPS of a point forecast is its absolute error

    clim = get(chr_, f"{v}_climatology")
    point("climatology", get(chr_, f"{v}_climatology_mean"))
    E["crps", v, "climatology"] = Bl.crps_quantiles(clim, obs, q).astype(np.float32)
    add_point("persistence", np.repeat(chr_[f"{v}_persistence"].values[..., None], len(LEADS), -1))
    sst = v == "sst"
    for name in ["512", "8192", "8192_joint"] + ["512_anomaly", "8192_anomaly"] * sst:
        qf = get(chr_, f"{v}_chronos2_ctx{name}")
        E["crps", v, "chr" + name] = Bl.crps_quantiles(qf, obs, q).astype(np.float32)
        point("chr" + name, qf[:, :, list(q).index(0.5)])
        if name.startswith("8192") and "joint" not in name:
            point("chr" + name + "_mean", quantile_mean(qf, q))
    for name in ["512", "1536"] + ["512_anomaly", "1536_anomaly"] * sst:
        add_point("ttm" + name, get(ttm, f"{v}_ttm_ctx{name}"))
    if sst:
        add_point("damped", get(chr_, "sst_damped_persistence"))
    for name, run in [("ttm_ft", "all-raw")] + [("ttm_ft_anomaly", "all-anomaly")] * sst:
        d = xr.open_dataset(RES / "ttm_finetune" / f"{run}_{TAG}")
        assert all(np.array_equal(d[c].values, chr_[c].values) for c in ("loc", "start")), f"{run}: other cells or starts"
        add_point(name, get(d, f"{v}_forecast"))
    return E


# ---------------------------------------------------------------- scores
class Scores:
    def __init__(self, E, weight, n_starts):
        self.E, self.w = E, weight.astype(np.float64)
        first = np.random.default_rng(0).integers(0, n_starts, (N_BOOT, int(np.ceil(n_starts / BLOCK))))
        self.boot = ((first[:, :, None] + np.arange(BLOCK)) % n_starts).reshape(N_BOOT, -1)[:, :n_starts]

    def mean(self, key, m):
        """Area-weighted mean by lead over the (cell, start) pairs in m, ignoring missing observations."""
        a, w = self.E[key], (self.w[:, None] * m)[..., None]
        ok = np.isfinite(a)
        return (np.where(ok, a, 0) * w).sum((0, 1)) / (ok * w).sum((0, 1))

    def skill(self, metric, v, name, m, ref="climatology"):
        r = self.mean((metric, v, name), m) / self.mean((metric, v, ref), m)
        return 1 - (np.sqrt(r) if metric == "se" else r)   # squared errors are reported as RMSE skill

    def reduction(self, metric, v, name, ref, m):
        """1 - error(name) / error(ref) by lead, with a 95% interval from a circular block bootstrap over starts."""
        a, b = self.E[metric, v, name], self.E[metric, v, ref]
        ok, w = np.isfinite(a) & np.isfinite(b), (self.w[:, None] * m)[..., None]
        x, y = ((np.where(ok, e, 0) * w).sum(0) for e in (a, b))
        lo, hi = np.percentile(1 - x[self.boot].sum(1) / y[self.boot].sum(1), [2.5, 97.5], axis=0)
        return 1 - x.sum(0) / y.sum(0), lo, hi


# ---------------------------------------------------------------- tables
def sgn(x, spec="+.2f", suffix=""):
    s = format(x, spec)
    return ("0.00" if s in ("+0.00", "-0.00") else s.replace("-", "−")) + suffix


def table(title, head, rows):
    return "\n".join([f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def make_tables(S, groups, csv):
    ALL, i7, i30 = groups["all"]["all"], LEADS.index(7), LEADS.index(30)
    out, leads = [], [f"{l} d" for l in LEADS]
    out.append(table("Table 1. CRPSS against the 30-year climatology, all cells",
                     ["Model"] + [f"{v} {l}" for v in ("SST", "SIC") for l in leads],
                     [[NAMES[n]] + [sgn(x) for v in ("sst", "sic") for x in S.skill("crps", v, n, ALL)]
                      for n in ("persistence", "ttm512", "ttm1536", "ttm_ft", "chr512", "chr8192", "chr8192_joint")]))

    def cells(v, metric, n):
        if (metric, v, n) not in S.E:
            return ["–", "–"]
        s = S.skill(metric, v, n, ALL)
        return [sgn(s[i7]), sgn(s[i30])]
    out.append(table("Table 2. Point-forecast skill against the climatological mean, all cells",
                     ["Model"] + [f"{v} {m} {l} d" for v in ("SST", "SIC") for m in ("MAE", "RMSE") for l in (7, 30)],
                     [[NAMES[n]] + sum([cells(v, m, n) for v in ("sst", "sic") for m in ("ae", "se")], [])
                      for n in ("persistence", "damped", "ttm512", "ttm_ft", "ttm_ft_anomaly", "chr8192")]))

    for k, title, first, kind in ((3, "by ice regime", "Regime", "regime"), (4, "by sector", "Sector", "sector"),
                                  (5, "by season of the start date", "Start season", "season")):
        rows = []
        for v, d in (("sst", 2), ("sic", 3)):
            for g, m in groups[kind].items():
                c, f = S.mean(("crps", v, "climatology"), m), S.mean(("crps", v, "chr8192"), m)
                s, t = S.skill("crps", v, "chr8192", m), S.skill("crps", v, "ttm_ft", m)
                rows.append([v.upper(), g.capitalize() if kind == "sector" else g, f"{c[i7]:.{d}f}", f"{f[i7]:.{d}f}",
                             f"{f[i30]:.{d}f}", sgn(s[i7]), sgn(s[i30]), sgn(t[i7]), sgn(t[i30])])
        out.append(table(f"Table {k}. Chronos-2 (8192 d) and fine-tuned TTM {title}",
                         ["Variable", first, "Climatology CRPS 7 d", "Chronos-2 CRPS 7 d", "Chronos-2 CRPS 30 d",
                          "Chronos-2 CRPSS 7 d", "Chronos-2 CRPSS 30 d", "Fine-tuned TTM CRPSS 7 d",
                          "Fine-tuned TTM CRPSS 30 d"], rows))

    # From saved score tables: the context sweep, the fine-tuning comparison and the climatology variants
    sweep = csv["sweep"].query("regime == 'all' and run == 'univariate'").set_index(["context", "lead"]).CRPSS_clim
    out.append(table("Table 6. Chronos-2 SST CRPSS by context length, all cells, every fourth start (66 starts)",
                     ["Context (days)", "≈ years"] + leads,
                     [[str(c), f"{c / 365.25:.1f}"] + [sgn(sweep[c, l]) for l in LEADS]
                      for c in (512, 1024, 2048, 4096, 8192)]))
    out.append(table("Table 7. Reduction in SST CRPS from forecasting the anomaly (positive = anomaly better)",
                     ["Model", "Cells"] + leads,
                     [[NAMES[n], g] + [sgn(100 * x, "+.1f", "%") for x in S.reduction("crps", "sst", n + "_anomaly", n, m)[0]]
                      for n in ("chr512", "chr8192", "ttm512", "ttm_ft")
                      for g, m in (("all", ALL), *((r, groups["regime"][r]) for r in ("perennial ice", "open water")))]))
    ft = csv["finetune"].query("regime == 'all'").set_index(["run", "lead"])
    rows = [[label] + [sgn(ft.CRPSS[run, l]) for l in LEADS] + [f"{100 * ft.cover80[run, 30]:.0f}%"]
            for run, label in (("zero-shot", "Zero-shot"), ("zero-shot + T2m", "Zero-shot + past T2m"),
                               ("zero-shot + T2m + neighbours", "Zero-shot + past T2m + neighbours"),
                               ("fine-tuned", "Fine-tuned"), ("fine-tuned + T2m", "Fine-tuned + past T2m"))]
    rows.append(["*Oracle: true future T2m (upper bound)*"]
                + [sgn(x) for x in S.skill("crps", "sst", "ORACLE_t2m_2048", ALL)] + ["–"])
    out.append(table("Table 8. CRPSS for Chronos-2 SST runs with a 2,048-day context, all cells",
                     ["Chronos-2 SST run (2048 d)"] + leads + ["80% interval coverage, 30 d"], rows))
    cv = csv["climatology"].query("group == 'all'").set_index(["variable", "model", "lead"])
    rows = []
    for v in ("sst", "sic"):
        rows.append([v.upper(), "Warming-aware climatology"]
                    + [sgn(cv.loc[(v, "climatology: ewm half-life 3 yr", l), c]) for l in (7, 30, 48)
                       for c in ("CRPSS_30yr", "CRPSS_chosen")])
        for n, model in (("persistence", "persistence"), ("ttm_ft", "TTM fine-tuned all-raw"),
                         ("chr512", "Chronos-2 ctx512"), ("chr8192", "Chronos-2 ctx8192")):
            s = S.skill("crps", v, n, ALL)
            rows.append([v.upper(), NAMES[n]] + sum([[sgn(s[LEADS.index(l)]), sgn(cv.CRPSS_chosen[v, model, l])]
                                                     for l in (7, 30, 48)], []))
    out.append(table("Table 9. CRPSS against the 30-year and the warming-aware climatology, all cells",
                     ["Variable", "Forecast"] + [f"{l} d vs {c}" for l in (7, 30, 48) for c in ("30-yr", "warming-aware")],
                     rows))
    return "\n".join(out)


def make_intervals(S, groups):
    everywhere = {("all", "all"): groups["all"]["all"]}
    by = lambda *kinds: {**everywhere, **{(k, g): m for k in kinds for g, m in groups[k].items()}}
    jobs = []                                              # (metric, variable, forecast, reference, groups)
    for v in ("sst", "sic"):
        jobs += [("crps", v, "chr8192", "climatology", by("regime", "sector", "season")),
                 ("crps", v, "chr8192", "chr512", by("regime", "season")),
                 ("crps", v, "chr8192_joint", "chr8192", by("regime")),
                 ("ae", v, "chr8192", "persistence", by()), ("ae", v, "ttm_ft", "climatology", by()),
                 ("ae", v, "ttm_ft", "ttm512", by())]
        jobs += [(k, v, "ttm_ft", r, by()) for k in ("ae", "se") for r in ("chr8192", "chr8192_mean")]
    jobs += [(k, "sst", "ttm_ft_anomaly", r, by()) for k in ("ae", "se")
             for r in ("chr8192", "chr8192_mean", "chr8192_anomaly", "chr8192_anomaly_mean", "damped")]
    jobs += [("crps", "sst", n + "_anomaly", n, by("regime")) for n in ("chr512", "chr8192", "ttm512", "ttm1536", "ttm_ft")]
    jobs += [("crps", "sst", "univariate_2048", "univariate_8192", by("regime"))]
    for c in (2048, 8192):
        jobs += [("crps", "sst", f"{r}_{c}", f"univariate_{c}", by()) for r in ("t2m_past", "nbr_past", "t2m_nbr_past")]
        jobs += [("crps", "sst", f"ORACLE_t2m_{c}", f"t2m_past_{c}", by())]
    label = {"crps": "CRPS", "ae": "MAE", "se": "MSE"}
    return pd.DataFrame([dict(metric=label[k], variable=v, forecast=a, reference=b, grouping=kind, group=g, lead=l,
                              reduction=x, ci_low=lo, ci_high=hi)
                         for k, v, a, b, gs in jobs for (kind, g), m in gs.items()
                         for l, x, lo, hi in zip(LEADS, *S.reduction(k, v, a, b, m))])


def make_extra(S, groups, lat):
    """Area share with CRPSS > 0 (cells whose climatology CRPS exceeds 0.001, i.e. not ice-free for SIC);
    CRPSS by latitude band, and by sector within seasonal ice."""
    rows, shape = [], groups["all"]["all"].shape
    for v in ("sst", "sic"):
        ref = np.nanmean(S.E["crps", v, "climatology"], 1)
        ok = S.w[:, None] * (ref > 1e-3)
        for n in ("persistence", "ttm512", "ttm_ft", "chr512", "chr8192"):
            share = (ok * (np.nanmean(S.E["crps", v, n], 1) < ref)).sum(0) / ok.sum(0)
            rows += [dict(quantity="area share with CRPSS > 0", variable=v, forecast=n, group="all", lead=l, value=x)
                     for l, x in zip(LEADS, share)]
        for a, b in ((60, 66), (66, 72), (72, 78), (78, 84), (84, 90)):
            m = np.broadcast_to(((lat >= a) & (lat < b))[:, None], shape)
            rows += [dict(quantity="CRPSS", variable=v, forecast="chr8192", group=f"{a}-{b}N", lead=l, value=x)
                     for l, x in zip(LEADS, S.skill("crps", v, "chr8192", m))]
        for g, m in groups["sector"].items():
            rows += [dict(quantity="CRPSS", variable=v, forecast="chr8192", group=f"{g}, seasonal ice only", lead=l, value=x)
                     for l, x in zip(LEADS, S.skill("crps", v, "chr8192", m & groups["regime"]["seasonal ice"]))]
    return pd.DataFrame(rows)


def main():
    with ProcessPoolExecutor(3) as pool:
        E = {k: a for part in pool.map(errors, ("sst", "sic", "covariates")) for k, a in part.items()}
    d = xr.open_dataset(RES / "chronos2_zeroshot" / f"chronos2_zeroshot_{TAG}")
    regime, month = d.regime.values.astype(str), pd.DatetimeIndex(d.start.values).month
    full = lambda x: np.broadcast_to(x, regime.shape)
    groups = {"all": {"all": np.ones(regime.shape, bool)}, "regime": {r: regime == r for r in REGIMES},
              "sector": {s: full(in_sector(d.lon.values, s)[:, None]) for s in SECTORS},
              "season": {s: full(month.isin(mm)) for s, mm in SEASONS.items()}}
    csv = {"sweep": pd.read_csv(RES / "chronos2_covariates" / "t2m-nbr-ctx-sweep_scores_66starts.csv"),
           "finetune": pd.read_csv(RES / "chronos2_finetune" / "comparison_scores.csv"),
           "climatology": pd.read_csv(RES / "climatology_variants" / "skill_change_2021-2025.csv")}
    S = Scores(E, d.weight.values, regime.shape[1])
    (OUT / "report_tables.md").write_text(make_tables(S, groups, csv))
    make_intervals(S, groups).to_csv(OUT / "report_intervals.csv", index=False, float_format="%.5f")
    make_extra(S, groups, d.lat.values).to_csv(OUT / "report_extra.csv", index=False, float_format="%.5f")
    print("wrote report_tables.md, report_intervals.csv and report_extra.csv to", OUT)


if __name__ == "__main__":
    main()
