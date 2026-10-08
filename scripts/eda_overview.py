"""Exploratory overview of the Arctic OISST subsets: climatology, trends, sea ice.

    python scripts/eda_overview.py [--recompute]

Writes figures and eda_summary.md to reports/eda/, cached stats to data/derived/.
Annual statistics use complete years only (1982-2025); 2026 is partial.
Sea-ice extent here only counts ice north of 60N (excludes e.g. the Sea of Okhotsk,
southern Bering Sea, Hudson Bay south of 60N and the Baltic), so winter maxima are
lower than hemispheric extent indices such as NSIDC's.
"""
import argparse
import sys
from pathlib import Path

import dask.array as dsa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import oisst  # noqa: E402
from oisst import analysis as A  # noqa: E402
from oisst.config import ROOT  # noqa: E402

OUT = ROOT / "reports" / "eda"
DERIVED = ROOT / "data" / "derived"
LAST_FULL_YEAR = 2025
CLIM = slice("1991", "2020")
HIST_BINS = np.arange(-2.0, 25.01, 0.1)


def compute_stats():
    ocean = A.ocean_mask()
    sst = oisst.open_product("sst.day.mean").sst.where(ocean)
    anom = oisst.open_product("sst.day.anom").anom.where(ocean)
    err = oisst.open_product("sst.day.err").err.where(ocean)
    ice = A.sea_ice()
    area = A.cell_area_km2(sst).where(ocean)
    full = slice("1982", str(LAST_FULL_YEAR))

    def by_year(da):
        return da.sel(time=full).groupby("time.year").mean()

    counts, _ = dsa.histogram(sst.data.ravel(), bins=HIST_BINS)
    return xr.Dataset({
        "sst_mean": A.area_mean(sst, area),
        "anom_mean": A.area_mean(anom, area),
        "err_mean": A.area_mean(err, area),
        "ice_extent": ((ice >= A.ICE_EXTENT_THRESHOLD) * area).sum(("lat", "lon")).where(ice.notnull().any(("lat", "lon"))) / 1e6,
        "ice_area": (ice * area).sum(("lat", "lon")).where(ice.notnull().any(("lat", "lon"))) / 1e6,
        "sst_annual_map": by_year(sst),
        "sst_clim_map": sst.sel(time=CLIM).mean("time"),
        "err_clim_map": err.sel(time=CLIM).mean("time"),
        "ice_mar_map": by_year(ice.where(ice.time.dt.month == 3)),
        "ice_sep_map": by_year(ice.where(ice.time.dt.month == 9)),
        "sst_hist": xr.DataArray(counts, dims="bin", coords={"bin": (HIST_BINS[:-1] + HIST_BINS[1:]) / 2}),
        "ocean": ocean,
    })


def per_decade(slope_per_year):
    return slope_per_year * 10


# ---------------------------------------------------------------------- figures

def fig_climatology(st):
    land = ~st.ocean.values
    panels = [
        (st.sst_clim_map, "Mean SST, 1991–2020", "°C", A.CMAP_ORANGE, -2, 10),
        (st.err_clim_map, "Mean SST error estimate, 1991–2020", "°C", A.CMAP_ORANGE, 0.1, 0.5),
        (st.ice_mar_map.sel(year=slice(1991, 2020)).mean("year"), "Mean March sea ice, 1991–2020", "concentration (0–1)", A.CMAP_BLUE, 0, 1),
        (st.ice_sep_map.sel(year=slice(1991, 2020)).mean("year"), "Mean September sea ice, 1991–2020", "concentration (0–1)", A.CMAP_BLUE, 0, 1),
    ]
    fig = plt.figure(figsize=(12, 12.5))
    for i, (da, title, unit, cmap, vmin, vmax) in enumerate(panels, start=1):
        ax = A.polar_axes(fig, 2, 2, i)
        mesh = A.polar_map(ax, da, land=land, cmap=cmap, vmin=vmin, vmax=vmax)
        cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", shrink=0.65, pad=0.07)
        cb.set_label(unit, color=A.INK_2)
        cb.outline.set_visible(False)
        ax.set_title(title, pad=14)
    fig.tight_layout()
    fig.savefig(OUT / "eda_1_climatology_maps.png")
    plt.close(fig)


def fig_trends(st):
    land = ~st.ocean.values
    sst_trend = per_decade(A.linear_trend(st.sst_annual_map)[0]).where(st.ocean)
    # Leave blank the ocean that never has September ice, so it doesn't read as land.
    ever_ice = st.ice_sep_map.max("year") > 0
    ice_trend = per_decade(A.linear_trend(st.ice_sep_map)[0]).where(st.ocean & ever_ice)
    lim_sst = float(np.nanpercentile(np.abs(sst_trend), 99))
    fig = plt.figure(figsize=(12, 6.6))
    for i, (da, title, unit, cmap, lim) in enumerate([
        (sst_trend, f"SST trend, 1982–{LAST_FULL_YEAR}", "°C per decade", A.CMAP_DIVERGING, lim_sst),
        # Reversed so ice loss (negative) reads warm/red, like warming SST.
        (ice_trend, f"September sea-ice trend, 1982–{LAST_FULL_YEAR}", "concentration change per decade",
         A.CMAP_DIVERGING.reversed(), 0.25),
    ], start=1):
        ax = A.polar_axes(fig, 1, 2, i)
        mesh = A.polar_map(ax, da, land=land, cmap=cmap, vmin=-lim, vmax=lim)
        cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", shrink=0.65, pad=0.08, extend="both")
        cb.set_label(unit, color=A.INK_2)
        cb.outline.set_visible(False)
        ax.set_title(title, pad=14)
    fig.tight_layout()
    fig.savefig(OUT / "eda_2_trend_maps.png")
    plt.close(fig)
    return sst_trend


def _annual(series):
    s = series.sel(time=slice("1982", str(LAST_FULL_YEAR))).groupby("time.year").mean()
    return s


def fig_timeseries(st):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    specs = [
        (st.sst_mean, "Arctic-mean SST (ocean north of 60°N)", "°C", A.SERIES[1]),
        (st.anom_mean, "Arctic-mean SST anomaly (vs. 1991–2020)", "°C", A.SERIES[1]),
        (st.ice_extent, "Sea-ice extent north of 60°N (cells ≥ 15% ice)", "million km²", A.SERIES[0]),
    ]
    for ax, (series, title, unit, color) in zip(axes, specs):
        ax.plot(series.time, series, color=color, linewidth=0.5, alpha=0.5, label="daily")
        annual = _annual(series)
        slope = per_decade(A.linear_trend(annual)[0])
        t_mid = pd.to_datetime([f"{y}-07-01" for y in annual.year.values])
        ax.plot(t_mid, annual, color=color, linewidth=2, label="annual mean")
        ax.set_title(f"{title}   trend {float(slope):+.2f} {unit}/decade")
        ax.set_ylabel(unit)
        ax.legend(loc="upper left", ncols=2)
    axes[1].axhline(0, color=A.AXIS, linewidth=1)
    fig.tight_layout()
    fig.savefig(OUT / "eda_3_timeseries.png")
    plt.close(fig)


def ice_min_max(st):
    ext = st.ice_extent.sel(time=slice("1982", str(LAST_FULL_YEAR))).to_series()
    yearly = ext.groupby(ext.index.year)
    return pd.DataFrame({"min": yearly.min(), "min_date": yearly.idxmin(), "max": yearly.max(), "max_date": yearly.idxmax()})


def fig_ice_min_max(mm):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    years = mm.index.values
    out = {}
    for col, color, label in [("max", A.SERIES[0], "annual maximum (late winter)"),
                              ("min", A.SERIES[1], "annual minimum (September)")]:
        slope, icpt = np.polyfit(years, mm[col], 1)
        out[col] = slope * 10
        ax.plot(years, mm[col], color=color, marker="o", markersize=4, linewidth=1.5, label=label)
        ax.plot(years, icpt + slope * years, color=color, linewidth=1, linestyle="--")
        ax.annotate(f"{slope * 10:+.2f} M km²/decade", (years[-1], icpt + slope * years[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", color=A.INK_2)
    lo = mm["min"].idxmin()
    ax.annotate(f"record low {mm.loc[lo, 'min']:.2f} M km²\n({mm.loc[lo, 'min_date'].date()})",
                (lo, mm.loc[lo, "min"]), xytext=(0, -30), textcoords="offset points", ha="center",
                color=A.INK_2, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=A.MUTED, lw=0.8))
    ax.set_ylim(0, None)
    ax.set_xlim(years[0] - 1, years[-1] + 8)
    ax.set_ylabel("million km²")
    ax.set_title("Annual maximum and minimum sea-ice extent north of 60°N (dashed: linear trend)")
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.63))
    fig.tight_layout()
    fig.savefig(OUT / "eda_4_ice_min_max.png")
    plt.close(fig)
    return out


def fig_seasonal(st):
    decades = [(1982, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, LAST_FULL_YEAR)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, series, title, unit in [
        (axes[0], st.sst_mean, "Arctic-mean SST seasonal cycle", "°C"),
        (axes[1], st.ice_extent, "Sea-ice extent seasonal cycle (north of 60°N)", "million km²"),
    ]:
        for (y0, y1), color in zip(decades, A.SERIES):
            s = series.sel(time=slice(str(y0), str(y1)))
            s = s.where(s.time.dt.dayofyear < 366, drop=True)
            clim = s.groupby("time.dayofyear").mean()
            ax.plot(clim.dayofyear, clim, color=color, linewidth=1.6, label=f"{y0}–{y1}")
        ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335],
                      ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        ax.set_xlim(1, 365)
        ax.set_ylabel(unit)
        ax.set_title(title)
    axes[0].legend(loc="upper left", title="mean over", title_fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "eda_5_seasonal_by_decade.png")
    plt.close(fig)


def fig_distribution(st):
    h = st.sst_hist
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(h.bin, h, width=0.1, color=A.SERIES[1], linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("SST (°C)")
    ax.set_ylabel("count of ocean cell-days (log)")
    ax.set_title("Distribution of daily SST values over ocean, 1982–2026")
    peak = h.sel(bin=slice(-2, -1.7))
    share = float(peak.sum() / h.sum() * 100)
    ax.annotate(f"{share:.0f}% of values at −2 to −1.7 °C:\nfreezing-point water under or near ice",
                (float(peak.idxmax()), float(peak.max())), xytext=(30, -10), textcoords="offset points",
                color=A.INK_2, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=A.MUTED, lw=0.8))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "eda_6_sst_distribution.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    OUT.mkdir(parents=True, exist_ok=True)
    A.apply_style()

    print("Computing overview statistics (first run reads all ~7 GB)...")
    st = A.cached(DERIVED / "overview_stats.nc", compute_stats, args.recompute)

    fig_climatology(st)
    sst_trend = fig_trends(st)
    fig_timeseries(st)
    mm = ice_min_max(st)
    ice_trends = fig_ice_min_max(mm)
    fig_seasonal(st)
    fig_distribution(st)

    sst_annual = _annual(st.sst_mean)
    anom_annual = _annual(st.anom_mean)
    lines = [
        "# Exploratory overview — Arctic (60–90°N) OISST", "",
        f"Complete years 1982–{LAST_FULL_YEAR}; climatology 1991–2020. "
        "Sea-ice extent counts only ice north of 60°N.", "",
        "## SST", "",
        f"- Arctic-mean SST trend: **{float(per_decade(A.linear_trend(sst_annual)[0])):+.3f} °C/decade**",
        f"- Warmest year: {int(anom_annual.idxmax())} (anomaly {float(anom_annual.max()):+.2f} °C); "
        f"coldest: {int(anom_annual.idxmin())} ({float(anom_annual.min()):+.2f} °C)",
        f"- Gridpoint SST trends range from {float(sst_trend.min()):+.2f} to {float(sst_trend.max()):+.2f} °C/decade "
        f"(median {float(sst_trend.median()):+.2f})",
        f"- Mean error estimate (area-mean): {float(st.err_mean.mean()):.2f} °C", "",
        "## Sea ice (extent, cells ≥ 15%)", "",
        f"- Annual minimum trend: **{ice_trends['min']:+.2f} million km²/decade**; "
        f"record low {mm['min'].min():.2f} million km² in {mm['min'].idxmin()}",
        f"- Annual maximum trend: **{ice_trends['max']:+.2f} million km²/decade**", "",
        "## Caveats", "",
        "- North of 60°N the winter Arctic is nearly fully ice-covered, so the maximum is capped by the "
        "available ocean area; the real winter decline happens mostly south of 60°N, which this subset excludes.",
        "- The ice series shows step changes (around 2005 and 2016–2021) that look like changes in the "
        "satellite inputs to OISST rather than climate. Treat trends in the maximum and in winter SST "
        "(which is derived from ice under ice cover) with caution.",
        "- Speckled trends along the Canadian Archipelago coasts come from coastal mixing of land and "
        "ice in the coarse 0.25° grid.", "",
        "## Annual minimum/maximum extent", "",
        mm.assign(min_date=mm.min_date.dt.strftime("%m-%d"), max_date=mm.max_date.dt.strftime("%m-%d"))
          .round(2).to_markdown(), "",
    ]
    (OUT / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:16]))
    print(f"\nFigures and summary written to {OUT}")


if __name__ == "__main__":
    main()
