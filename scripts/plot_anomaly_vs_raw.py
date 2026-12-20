"""Zero-shot Chronos-2: CRPS when forecasting the SST anomaly minus CRPS when forecasting raw SST, by start date,
for one year and without perennial-ice cells.

    python scripts/plot_anomaly_vs_raw.py                # 2025
    python scripts/plot_anomaly_vs_raw.py --year 2023

Uses the weekly zero-shot results (261 starts, 2021-2025). The ice regime is the results file's own label (previous
year's ice cover), so "perennial ice" is excluded per cell and year. Writes to results/analysis/figures/:
  anomaly_vs_raw_<year>_no_perennial.png     seasonal ice and open water pooled, one panel per context length
  anomaly_vs_raw_<year>_by_regime.png        the same with one row per regime
  anomaly_vs_raw_<year>.csv                  the plotted values
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oisst import analysis as A
from oisst import baselines as Bl

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--year", type=int, default=2025, choices=range(2021, 2026))
year = parser.parse_args().year

LEADS, CONTEXTS = [1, 7, 14, 30, 48], [512, 8192]
GROUPS = {"seasonal ice + open water": ["seasonal ice", "open water"], "seasonal ice": ["seasonal ice"], "open water": ["open water"]}
OUT = ROOT / "results" / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

ds = xr.open_dataset(ROOT / "results" / "chronos2_zeroshot" / "chronos2_zeroshot_2021-2025_1579loc_261starts.nc")
ds = ds.isel(start=np.flatnonzero(ds.start.dt.year.values == year)).sel(lead=LEADS)
starts, Q = pd.DatetimeIndex(ds.start.values), ds["quantile"].values
obs, regime = ds.sst_obs.values, ds.regime.values.astype(str)                       # (N, K, leads), (N, K)
w = ds.weight.values.astype(np.float64)[:, None, None]

rows, pooled = [], []
for L in CONTEXTS:
    raw = Bl.crps_quantiles(ds[f"sst_chronos2_ctx{L}"].values, obs, Q)
    anom = Bl.crps_quantiles(ds[f"sst_chronos2_ctx{L}_anomaly"].values, obs, Q)
    for g, regs in GROUPS.items():
        ww = w * np.isin(regime, regs)[..., None] * np.isfinite(raw) * np.isfinite(anom)
        a, r = (np.nan_to_num(anom) * ww).sum(0), (np.nan_to_num(raw) * ww).sum(0)  # (K, leads)
        d = (a - r) / ww.sum(0)
        rows += [dict(context=L, group=g, start=s, lead=l, crps_difference=d[k, j]) for k, s in enumerate(starts) for j, l in enumerate(LEADS)]
        pooled += [dict(context=L, group=g, lead=l, crps_raw=r[:, j].sum() / ww[..., j].sum(), reduction=1 - a[:, j].sum() / r[:, j].sum())
                   for j, l in enumerate(LEADS)]
D = pd.DataFrame(rows)
D.to_csv(OUT / f"anomaly_vs_raw_{year}.csv", index=False)

A.apply_style()
COLORS = A.CMAP_BLUE(np.linspace(0.35, 1.0, len(LEADS)))


def figure(groups, path, title):
    fig, axes = plt.subplots(len(groups), 2, figsize=(12, 3.0 * len(groups) + 1.1), sharex=True, sharey=True, squeeze=False, layout="constrained")
    for i, g in enumerate(groups):
        for ax, L in zip(axes[i], CONTEXTS):
            for l, c in zip(LEADS, COLORS):
                s = D[(D.context == L) & (D.group == g) & (D.lead == l)]
                ax.plot(s.start, s.crps_difference, "-o", color=c, ms=3, lw=1.6, label=f"{l} day" + "s" * (l > 1))
            ax.axhline(0, color=A.INK_2, lw=0.8, zorder=0)
            ax.set_title(f"{L:,} days of context" + (f", {g}" if len(groups) > 1 else ""))
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, 2)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        axes[i, 0].set_ylabel("CRPS difference (°C)\nnegative = anomaly better")
    for ax in axes[-1]:
        ax.set_xlabel(f"forecast start date ({year})")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=len(LEADS), title="lead time")
    fig.savefig(path, dpi=200)
    print("wrote", path.relative_to(ROOT))


figure(["seasonal ice + open water"], OUT / f"anomaly_vs_raw_{year}_no_perennial.png",
       f"SST forecasts, anomaly minus raw SST: seasonal ice and open water, {year}")
figure(["seasonal ice", "open water"], OUT / f"anomaly_vs_raw_{year}_by_regime.png", f"SST forecasts, anomaly minus raw SST, {year}")

n = {g: int(np.isin(regime[:, 0], regs).sum()) for g, regs in GROUPS.items()}
print(f"{year}: {len(starts)} weekly starts {starts[0].date()} .. {starts[-1].date()}; cells {n}, perennial ice excluded: {(regime[:, 0] == 'perennial ice').sum()}"
      f"; labels constant within the year: {(regime == regime[:, :1]).all()}")
P = pd.DataFrame(pooled)
print((100 * P.pivot(index=["group", "lead"], columns="context", values="reduction")).round(1).to_string())
m = D.loc[D.groupby(["context", "group", "lead"]).crps_difference.idxmin()]
print(m[m.lead >= 30].to_string(index=False, float_format="%.3f"))
