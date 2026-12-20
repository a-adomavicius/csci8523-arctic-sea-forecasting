"""Compare the LoRA fine-tuned Chronos-2 runs with the zero-shot runs (SST, context 2048, 261 weekly starts).

    python scripts/compare_chronos2_finetune.py

Same cells, starts, weights and circular 56-day block bootstrap over start dates as the covariate section of
notebooks/analysis_from_results.ipynb. Writes to results/chronos2_finetune/: comparison_scores.csv (CRPSS, bias,
80% and 98% interval coverage), comparison_reduction.csv (CRPS reductions with 95% intervals), comparison_by_year.csv
and figures/finetune_vs_zeroshot.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oisst import analysis as A

FT, CV = ROOT / "results" / "chronos2_finetune", ROOT / "results" / "chronos2_covariates"
LEADS, REGIMES = [1, 7, 14, 30, 48], ["all", "perennial ice", "seasonal ice", "open water"]
zs = xr.open_dataset(CV / "final-weekly-ctx2048_2021-2025_1579loc_261starts.nc")
ft = {n: xr.open_dataset(FT / f"{n}_2021-2025_1579loc_261starts.nc") for n in ("ft-univariate", "ft-t2m")}
SRC = {"zero-shot": (zs, "univariate"), "zero-shot + T2m": (zs, "t2m_past"),
       "fine-tuned": (ft["ft-univariate"], "ft_univariate"), "fine-tuned + T2m": (ft["ft-t2m"], "ft_t2m_past"),
       "zero-shot + T2m + neighbours": (zs, "t2m_nbr_past")}
for d in ft.values():
    for v in ("loc", "start", "lead", "weight", "regime", "sst_obs"):
        assert np.array_equal(d[v].values, zs[v].values, equal_nan=v in ("weight", "sst_obs")), f"{v} differs between files"
crps = {n: d[f"sst_crps_{v}_ctx2048"].values for n, (d, v) in SRC.items()}
clim, obs = zs.sst_crps_climatology.values, zs.sst_obs.values
w, reg, starts = zs.weight.values.astype(np.float64), zs.regime.values.astype(str), pd.DatetimeIndex(zs.start.values)
K = len(starts)
block = 8                                                              # 56 days of weekly starts
first = np.random.default_rng(0).integers(0, K, (1000, int(np.ceil(K / block))))
boot = ((first[:, :, None] + np.arange(block)) % K).reshape(1000, -1)[:, :K]
mask = lambda r: np.ones(reg.shape, bool) if r == "all" else reg == r
sums = lambda a, m: (np.where(np.isfinite(a), a, 0) * (w[:, None] * m)[..., None]).sum(0)      # (start, lead)

PAIRS = [("fine-tuned", "zero-shot"), ("fine-tuned + T2m", "zero-shot + T2m"), ("fine-tuned + T2m", "fine-tuned"),
         ("zero-shot + T2m", "zero-shot"), ("fine-tuned + T2m", "zero-shot"), ("fine-tuned + T2m", "zero-shot + T2m + neighbours")]
S = {(r, n): sums(c, mask(r)) for r in REGIMES for n, c in {**crps, "climatology": clim}.items()}
red, rows = {}, []
for r in REGIMES:
    for a, b in PAIRS:
        x, y = S[r, a], S[r, b]
        lo, hi = np.percentile(1 - x[boot].sum(1) / y[boot].sum(1), [2.5, 97.5], axis=0)
        red[r, a, b] = (1 - x.sum(0) / y.sum(0), lo, hi)
        rows += [dict(regime=r, lead=l, comparison=f"{a} vs {b}", reduction=red[r, a, b][0][l - 1], ci_low=lo[l - 1], ci_high=hi[l - 1]) for l in LEADS]
R = pd.DataFrame(rows)
R.to_csv(FT / "comparison_reduction.csv", index=False)
R["text"] = [f"{100 * x:+.1f} [{100 * l:+.1f},{100 * h:+.1f}]{'*' if l > 0 or h < 0 else ''}" for x, l, h in zip(R.reduction, R.ci_low, R.ci_high)]

iq = [l - 1 for l in LEADS]
tab = []
for n, (d, v) in SRC.items():
    q = d[f"sst_q_{v}_ctx2048"].isel(quantile=[0, 2, 10, 18, 20], lead=iq).values
    o = obs[..., iq]
    for r in REGIMES:
        ww = (w[:, None] * mask(r))[..., None] * np.isfinite(o)
        mean = lambda a: (np.where(np.isfinite(o), a, 0) * ww).sum((0, 1)) / ww.sum((0, 1))
        b, c80, c98 = mean(q[:, :, 2] - o), mean((o >= q[:, :, 1]) & (o <= q[:, :, 3])), mean((o >= q[:, :, 0]) & (o <= q[:, :, 4]))
        sk = 1 - S[r, n].sum(0) / S[r, "climatology"].sum(0)
        tab += [dict(regime=r, lead=l, run=n, CRPSS=sk[l - 1], bias=b[i], cover80=c80[i], cover98=c98[i]) for i, l in enumerate(LEADS)]
T = pd.DataFrame(tab)
T.to_csv(FT / "comparison_scores.csv", index=False)
Y = pd.DataFrame([dict(year=y, lead=l, comparison=f"{a} vs {b}", reduction=1 - S["all", a][starts.year == y].sum(0)[l - 1] / S["all", b][starts.year == y].sum(0)[l - 1])
                  for y in range(2021, 2026) for a, b in PAIRS[:4] for l in (7, 30, 48)])
Y.to_csv(FT / "comparison_by_year.csv", index=False)

A.apply_style()
x = np.arange(1, 49)
style = {("fine-tuned", "zero-shot"): (A.INK_2, "o", "fine-tuning, SST only"),
         ("fine-tuned + T2m", "zero-shot + T2m"): (A.SERIES[2], "s", "fine-tuning, SST + past T2m"),
         ("fine-tuned + T2m", "fine-tuned"): (A.SERIES[6], "D", "adding past T2m to the fine-tuned model")}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), layout="constrained")
for ax, r in zip(axes, REGIMES):
    for p, (col, mk, lab) in style.items():
        e, lo, hi = red[r, p[0], p[1]]
        ax.fill_between(x, 100 * lo, 100 * hi, color=col, alpha=0.15, lw=0)
        ax.plot(x, 100 * e, color=col, marker=mk, markevery=(6, 10), ms=5, lw=2, label=lab)
    ax.axhline(0, color=A.INK_2, lw=0.8)
    ax.set_title("all cells" if r == "all" else r)
    ax.set_xlabel("lead time (days)")
axes[0].set_ylabel("CRPS reduction (%)")
fig.suptitle("Chronos-2 fine-tuned on 1994–2019, SST forecasts for 2021–2025: above 0 = better (band = 95% interval; own y-range per panel)", x=0.01, ha="left", fontsize=11)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
fig.savefig(FT / "figures" / "finetune_vs_zeroshot.png", dpi=150)

pd.set_option("display.width", 250)
print(T[T.regime == "all"].pivot(index="lead", columns="run", values="CRPSS")[list(SRC)].round(3).to_string())
for v in ("bias", "cover80", "cover98"):
    print(v, "\n" + T[(T.regime == "all")].pivot(index="lead", columns="run", values=v)[list(SRC)].round(3).to_string())
print(T[(T.regime != "all") & T.lead.isin([7, 30, 48])].pivot(index=["regime", "lead"], columns="run", values="CRPSS")[list(SRC)].round(3).to_string())
for i in range(0, 6, 3):
    print(R.pivot(index=["regime", "lead"], columns="comparison", values="text")[[f"{a} vs {b}" for a, b in PAIRS[i:i + 3]]].reindex(REGIMES, level=0).to_string())
print((100 * Y.pivot(index=["comparison", "lead"], columns="year", values="reduction")).round(1).to_string())
