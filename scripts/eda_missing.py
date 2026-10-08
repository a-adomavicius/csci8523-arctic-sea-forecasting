"""Missing-value audit of the Arctic OISST subsets.

Answers: how much of the grid is land, where the NaNs are, and which "missing"
values are really something else (open water in the ice product, freezing-point
fill under ice in SST).

    python scripts/eda_missing.py [--recompute]

Writes figures and missing_summary.md to reports/eda/, cached stats to data/derived/.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import oisst  # noqa: E402
from oisst import analysis as A  # noqa: E402
from oisst.config import ROOT  # noqa: E402

PRODUCTS = {"sst.day.mean": "sst", "sst.day.anom": "anom", "sst.day.err": "err", "icec.day.mean": "icec"}
FREEZING_FILL = -1.79  # OISST sets SST under ice to the freezing point, -1.8 degC
OUT = ROOT / "reports" / "eda"
DERIVED = ROOT / "data" / "derived"


def compute_stats():
    ocean = A.ocean_mask()
    out = {}
    for product, var in PRODUCTS.items():
        da = oisst.open_product(product)[var]
        nan = da.isnull()
        out[f"{var}_nan_ocean_cells"] = nan.where(ocean).sum(("lat", "lon"))        # per day
        out[f"{var}_nan_land_cells"] = nan.where(~ocean).sum(("lat", "lon"))        # per day
        out[f"{var}_nan_frac_map"] = nan.mean("time")                               # per cell
        if var == "sst":
            fill = da <= FREEZING_FILL
            out["sst_fill_ocean_cells"] = fill.where(ocean).sum(("lat", "lon"))
            out["sst_fill_frac_map"] = fill.where(ocean).mean("time")
    ds = xr.Dataset(out)
    ds["ocean"] = ocean
    ds.attrs["n_ocean_cells"] = int(ocean.sum())
    ds.attrs["n_land_cells"] = int((~ocean).sum())
    return ds


def time_checks():
    """Gaps and duplicates in each product's time axis."""
    rows = []
    for product, var in PRODUCTS.items():
        t = pd.DatetimeIndex(oisst.open_product(product).time.values)
        full = pd.date_range(t.min(), t.max(), freq="D")
        rows.append({"product": product, "first day": t.min().date(), "last day": t.max().date(),
                     "days": len(t), "missing days": len(full.difference(t)),
                     "duplicate days": int(t.duplicated().sum())})
    return pd.DataFrame(rows)


def ice_gap_days(st):
    """Days on which the ice product has no value anywhere over the ocean."""
    return st.time.where(st.icec_nan_ocean_cells == st.attrs["n_ocean_cells"], drop=True)


def gap_periods(days):
    """Collapse a list of days into contiguous (start, end, n_days) periods."""
    t = pd.DatetimeIndex(days.values)
    if not len(t):
        return []
    breaks = np.where(np.diff(t) != np.timedelta64(1, "D"))[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(t) - 1]
    return [(t[s].date(), t[e].date(), e - s + 1) for s, e in zip(starts, ends)]


def summary_table(st):
    n_ocean, n_land = st.attrs["n_ocean_cells"], st.attrs["n_land_cells"]
    n_cells, n_days = n_ocean + n_land, st.sizes["time"]
    n_gap = ice_gap_days(st).sizes["time"]
    rows = []
    for var in PRODUCTS.values():
        nan_o = float(st[f"{var}_nan_ocean_cells"].sum())
        nan_l = float(st[f"{var}_nan_land_cells"].sum())
        # For sea ice, ocean NaN is mostly open water; whole-day gaps are the real missing data.
        gap_o = n_gap * n_ocean if var == "icec" else 0
        rows.append({
            "variable": var,
            "NaN, all values (%)": 100 * (nan_o + nan_l) / (n_cells * n_days),
            "NaN on land (% of land values)": 100 * nan_l / (n_land * n_days),
            "NaN on ocean (% of ocean values)": 100 * nan_o / (n_ocean * n_days),
            "  of which open water (%)": 100 * (nan_o - gap_o) / (n_ocean * n_days) if var == "icec" else 0.0,
            "  of which truly missing (%)": 100 * (gap_o if var == "icec" else nan_o) / (n_ocean * n_days),
        })
    return pd.DataFrame(rows)


def fig_land(st):
    ocean = st.ocean
    land_frac_by_lat = (~ocean).mean("lon")
    bands = land_frac_by_lat.groupby_bins("lat", np.arange(60, 91, 5)).mean() * 100

    fig = plt.figure(figsize=(11, 4.8))
    ax = A.polar_axes(fig, 1, 2, 1)
    A.polar_map(ax, ocean.where(ocean), land=~ocean.values, cmap=A.CMAP_BLUE, vmin=0, vmax=3)
    ax.set_title(f"Land (gray) and ocean (blue) cells north of 60°N\n"
                 f"{100 * float((~ocean).mean()):.1f}% of grid cells are land", pad=14)

    ax2 = fig.add_subplot(1, 2, 2)
    labels = [f"{int(b.left)}–{int(b.right)}°N" for b in bands.lat_bins.values]
    ax2.barh(labels, bands.values, color=A.SERIES[0], height=0.6)
    for y, v in enumerate(bands.values):
        ax2.text(v + 1, y, f"{v:.0f}%", va="center", color=A.INK_2)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Land share of grid cells (%)")
    ax2.grid(axis="y", visible=False)
    ax2.set_title("Land share by latitude band")
    fig.tight_layout()
    fig.savefig(OUT / "missing_1_land.png")
    plt.close(fig)


def fig_by_variable(table, ocean_frac):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    y = np.arange(len(table))[::-1]
    # Split each variable's overall NaN share (% of all values) into its sources.
    parts = [
        (table["NaN on land (% of land values)"] * (1 - ocean_frac), A.LAND, "land"),
        (table["  of which open water (%)"] * ocean_frac, A.SERIES[0], "ocean: open water (ice = 0)"),
        (table["  of which truly missing (%)"] * ocean_frac, A.SERIES[1], "ocean: truly missing"),
    ]
    left = np.zeros(len(table))
    for values, color, label in parts:
        ax.barh(y, values, left=left, color=color, height=0.55, label=label, edgecolor=A.SURFACE, linewidth=1)
        left += values.values
    for yi, (_, row) in zip(y, table.iterrows()):
        note = f"   ocean: {row['NaN on ocean (% of ocean values)']:.3g}% of ocean values"
        if row["  of which open water (%)"] > 0:
            note += f" ({row['  of which truly missing (%)']:.2g}% truly missing)"
        ax.text(row["NaN, all values (%)"] + 1.2, yi, f"{row['NaN, all values (%)']:.1f}%{note}",
                va="center", color=A.INK_2)
    ax.set_yticks(y, table["variable"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of all values that are NaN (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    ax.set_title("Where the NaNs come from, by variable", pad=26)
    fig.tight_layout()
    fig.savefig(OUT / "missing_2_by_variable.png")
    plt.close(fig)


def fig_ocean_maps(st):
    land = ~st.ocean.values
    panels = [
        (st.icec_nan_frac_map.where(st.ocean) * 100, "Sea ice: % of days stored as NaN\n= days with open water", A.CMAP_BLUE),
        (st.sst_fill_frac_map * 100, "SST: % of days at the freezing point\n(≤ −1.79 °C; a rough proxy for ice cover)", A.CMAP_BLUE),
        (st.anom_nan_frac_map.where(st.ocean) * 100, "SST anomaly: % of days NaN over ocean", A.CMAP_ORANGE),
    ]
    fig = plt.figure(figsize=(15, 5.4))
    for i, (da, title, cmap) in enumerate(panels, start=1):
        ax = A.polar_axes(fig, 1, 3, i)
        vmax = 100 if i < 3 else max(float(da.max()), 1e-3)
        mesh = A.polar_map(ax, da, land=land, cmap=cmap, vmin=0, vmax=vmax)
        cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", shrink=0.7, pad=0.08)
        cb.set_label("% of days", color=A.INK_2)
        cb.outline.set_visible(False)
        ax.set_title(title, pad=14)
    fig.tight_layout()
    fig.savefig(OUT / "missing_3_ocean_maps.png")
    plt.close(fig)


def fig_timeseries(st):
    n_ocean = st.attrs["n_ocean_cells"]
    gaps = ice_gap_days(st)
    open_water = (st.icec_nan_ocean_cells / n_ocean * 100).drop_sel(time=gaps.time)
    fill = st.sst_fill_ocean_cells / n_ocean * 100

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True)
    for ax, series, color, title in [
        (axes[0], open_water, A.SERIES[0], "Sea ice stored as NaN over ocean (open water), % of ocean cells"),
        (axes[1], fill, A.SERIES[1], "SST at or below −1.79 °C (freezing point), % of ocean cells"),
    ]:
        ax.plot(series.time, series, color=color, linewidth=0.5, alpha=0.55)
        annual = series.resample(time="YS").mean()
        ax.plot(annual.time + np.timedelta64(182, "D"), annual, color=color, linewidth=2, label="annual mean")
        ax.set_ylim(0, 100)
        ax.set_title(title)
        ax.legend(loc="upper left")
    for start, end, n in gap_periods(gaps):
        axes[0].axvspan(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1), color=A.MUTED, alpha=0.35, lw=0)
        if n > 10:
            axes[0].annotate(f"no ice data\n{start} – {end}", (pd.Timestamp(end), 75), xytext=(6, 0),
                             textcoords="offset points", color=A.INK_2, fontsize=8)
    axes[0].text(0.995, 0.96, "gray bands: days with no ice data", transform=axes[0].transAxes,
                 ha="right", va="top", color=A.MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "missing_4_timeseries.png")
    plt.close(fig)


def anomaly_nan_details(st):
    per_day = st.anom_nan_ocean_cells
    days = per_day.where(per_day > 0, drop=True)
    cells = st.anom_nan_frac_map.where(st.ocean & (st.anom_nan_frac_map > 0), drop=True)
    return days, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    OUT.mkdir(parents=True, exist_ok=True)
    A.apply_style()

    print("Computing missing-value statistics (first run reads all ~7 GB)...")
    st = A.cached(DERIVED / "missing_stats.nc", compute_stats, args.recompute)
    ocean_frac = st.attrs["n_ocean_cells"] / (st.attrs["n_ocean_cells"] + st.attrs["n_land_cells"])

    table = summary_table(st)
    times = time_checks()
    days, cells = anomaly_nan_details(st)

    fig_land(st)
    fig_by_variable(table, ocean_frac)
    fig_ocean_maps(st)
    fig_timeseries(st)

    lines = [
        "# Missing-value audit — Arctic (60–90°N) OISST subsets", "",
        f"Grid: {st.sizes['lat']} × {st.sizes['lon']} cells, {st.sizes['time']} days. "
        f"Land cells: {st.attrs['n_land_cells']} ({100 * (1 - ocean_frac):.1f}%), "
        f"ocean cells: {st.attrs['n_ocean_cells']}.", "",
        "## NaN share by variable", "", table.to_markdown(index=False, floatfmt=".3f"), "",
        "## Time axis", "", times.to_markdown(index=False), "",
        "## Sea ice: days with no data", "",
        "The ice product stores open water as NaN, so ocean NaN is mostly *not* missing data "
        "(`oisst.analysis.sea_ice()` converts it to 0). Truly missing are whole days with no "
        "value anywhere:", "",
        "| start | end | days |", "|---|---|---|",
        *[f"| {s} | {e} | {n} |" for s, e, n in gap_periods(ice_gap_days(st))], "",
        f"Land cells with at least one ice value (mask mismatch at coasts): "
        f"{int(((st.icec_nan_frac_map < 1) & ~st.ocean).sum())}. `sea_ice()` drops them.", "",
        "## SST anomaly NaNs over ocean", "",
        f"{int(days.sum())} NaN values over ocean on {days.sizes['time']} day(s) "
        f"in {cells.count().item()} cell(s).", "",
    ]
    if days.sizes["time"]:
        top = days.to_series().sort_values(ascending=False).head(10)
        lines += ["| day | ocean cells NaN |", "|---|---|"] + [f"| {d.date()} | {int(n)} |" for d, n in top.items()] + [""]
    (OUT / "missing_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nFigures and summary written to {OUT}")


if __name__ == "__main__":
    main()
