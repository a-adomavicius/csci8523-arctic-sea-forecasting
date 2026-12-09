"""Training data for fine-tuning forecasters on the evaluation cells.

Pieces shared by the fine-tuning notebooks:

* `select_locations`, `load_cells`: the same ~100 km equal-area cells as the zero-shot notebooks, with SST and
  SIC as (cell, day) arrays. SIC no-data days stay NaN in the targets and are interpolated in the model inputs.
* `regimes_by_year`: the ice regime of each cell for forecasts starting in a given year, from the previous
  year's ice cover (as in the zero-shot evaluation).
* `SECTORS`, `holdout_masks`: longitude sectors for the spatial holdout (Test B). The sector can be rotated,
  and a buffer zone around it is excluded from training.
* `sample_windows`, `WindowDataset`: random (cell, start day) training windows, optionally as anomalies from
  the rolling climatology of each window's start year.
"""
import numpy as np
import pandas as pd
import xarray as xr

from . import analysis as A
from . import baselines as Bl
from . import open_product

REGIMES = ["perennial ice", "seasonal ice", "open water"]

# Longitude sectors for the spatial holdout, as (from, to) in degrees east, going east from `from` to `to`.
# Each is 90 degrees wide. Cells near the pole are close to every sector, so use a buffer (holdout_masks).
SECTORS = {
    "pacific": (150, -120),     # East Siberian, Chukchi and Beaufort seas
    "canadian": (-120, -30),    # Canadian Archipelago, Baffin Bay, Labrador Sea
    "atlantic": (-30, 60),      # Greenland, Norwegian and Barents seas
    "siberian": (60, 150),      # Kara and Laptev seas
}


def select_locations(ocean, lat, lon, spacing_km=100):
    """(lat_idx, lon_idx, weight) of an approximately equal-area subsample of ocean cells; identical to the
    zero-shot notebooks' selection."""
    km_per_cell = 2 * np.pi * A.EARTH_RADIUS_KM / 1440
    lat_step = max(1, round(spacing_km / km_per_cell))
    li_all, lj_all, w_all = [], [], []
    for i in range(0, len(lat), lat_step):
        lon_step = max(1, round(spacing_km / (km_per_cell * np.cos(np.deg2rad(lat[i])))))
        lon_step = min(lon_step, len(lon))
        offset = (i // lat_step * lon_step // 2) % lon_step
        j = np.arange(offset, len(lon), lon_step)
        j = j[ocean[i, j]]
        li_all.append(np.full(len(j), i))
        lj_all.append(j)
        w_all.append(np.full(len(j), np.cos(np.deg2rad(lat[i])) * lon_step * lat_step))
    return np.concatenate(li_all), np.concatenate(lj_all), np.concatenate(w_all)


def load_cells(lat_idx, lon_idx, t_begin=None, t_end=None):
    """SST and SIC at the given cells as float32 (cell, day) arrays.

    Returns (times, sst, sic, sic_filled): `sic` keeps NaN on days with no ice data anywhere (use it for
    targets, scoring and climatology); `sic_filled` interpolates those days in time (use it as model input).
    """
    pts = dict(lat=xr.DataArray(np.asarray(lat_idx), dims="loc"), lon=xr.DataArray(np.asarray(lon_idx), dims="loc"))
    sst = open_product("sst.day.mean").sst.sel(time=slice(t_begin, t_end)).isel(**pts).load()
    sic = A.sea_ice().sel(time=slice(t_begin, t_end)).isel(**pts).load()
    times = pd.DatetimeIndex(sst.time.values)
    assert (np.diff(times.values) == np.timedelta64(1, "D")).all(), "time axis must be continuous daily"
    to_lt = lambda da: np.ascontiguousarray(da.values.T.astype(np.float32))
    return times, to_lt(sst), to_lt(sic), to_lt(sic.interpolate_na("time"))


def regimes_by_year(sic_filled, times, years):
    """{year: (N,) regime labels for forecasts starting in `year`}, from the previous year's ice cover:
    perennial ice if SIC >= 15% on >= 95% of days, open water if on <= 5%, seasonal ice otherwise."""
    out = {}
    for y in years:
        sel = times.year == y - 1
        assert sel.any(), f"no data for {y - 1}"
        frac = (sic_filled[:, sel] >= 0.15).mean(1)
        out[y] = np.where(frac >= 0.95, REGIMES[0], np.where(frac <= 0.05, REGIMES[2], REGIMES[1]))
    return out


def in_sector(lon, sector):
    """True where longitude `lon` (degrees east) lies in `sector` (a SECTORS name or a (from, to) pair)."""
    lo, hi = SECTORS[sector] if isinstance(sector, str) else sector
    width = (hi - lo) % 360 or 360
    return ((np.asarray(lon) - lo) % 360) < width


def holdout_masks(lat, lon, sector, buffer_km=200.0):
    """(test, buffer): cells in the held-out sector, and cells outside it within buffer_km of any of them.
    Train only on cells that are in neither."""
    test = in_sector(lon, sector)
    la, lo = np.deg2rad(np.asarray(lat)), np.deg2rad(np.asarray(lon))
    d = np.full(len(la), np.inf)
    for i in np.flatnonzero(test):        # great-circle distance to the nearest held-out cell
        h = np.sin((la - la[i]) / 2) ** 2 + np.cos(la) * np.cos(la[i]) * np.sin((lo - lo[i]) / 2) ** 2
        d = np.minimum(d, 2 * A.EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1))))
    return test, ~test & (d < buffer_km)


def valid_starts(times, first_day, last_target_day, context, horizon):
    """Indices s into `times` with a full context before s, s on/after first_day, and the last target day
    (s + horizon - 1) on/before last_target_day."""
    s = np.arange(context, len(times) - horizon + 1)
    keep = (times[s] >= pd.Timestamp(first_day)) & (times[s + horizon - 1] <= pd.Timestamp(last_target_day))
    return s[keep]


def sample_windows(rng, starts, regime_of, cells, regimes, n, sampling="natural", month_weights=None, times=None):
    """Draw n (cell, start) training windows.

    starts: candidate start indices; regime_of(cell_idx, start_idx) -> labels; cells: allowed cell indices;
    regimes: allowed regime labels. sampling="natural" draws uniformly over all eligible (cell, start) pairs;
    "balanced" draws the same number from each allowed regime. month_weights: optional {month: weight} to
    over- or under-sample start months (e.g. emphasise melt and freeze-up).
    """
    cells = np.asarray(cells)
    nn = np.repeat(cells, len(starts))
    ss = np.tile(starts, len(cells))
    reg = regime_of(nn, ss)
    ok = np.isin(reg, regimes)
    nn, ss, reg = nn[ok], ss[ok], reg[ok]
    p = np.ones(len(nn))
    if month_weights:
        mw = {int(k): float(v) for k, v in month_weights.items()}   # JSON grids give string keys
        w = np.array([mw.get(m, 1.0) for m in range(1, 13)], dtype=float)
        p *= w[np.asarray(times.month)[ss] - 1]
    if sampling == "balanced":
        for r in regimes:
            sel = reg == r
            if sel.any():
                p[sel] /= p[sel].sum()
    elif sampling != "natural":
        raise ValueError(f"sampling must be 'natural' or 'balanced', not {sampling!r}")
    pick = rng.choice(len(nn), size=n, replace=len(nn) < n, p=p / p.sum())
    return nn[pick], ss[pick]


class WindowDataset:
    """Map-style dataset of (cell, start) windows for TinyTimeMixerForPrediction.

    x_in: (N, T) model inputs (no NaN); x_target: (N, T) targets (NaN = missing, masked in the loss).
    anom_tables: optional {year: (N, 365) climatology}; if given, windows are anomalies from the table of
    the window's start year. freq_token: passed through for TTM r2.1 models (None for the others).
    """

    def __init__(self, x_in, x_target, cells, starts, times, context, horizon, anom_tables=None, freq_token=None):
        self.x_in, self.x_target, self.cells, self.starts = x_in, x_target, np.asarray(cells), np.asarray(starts)
        self.context, self.horizon, self.anom_tables, self.freq_token = context, horizon, anom_tables, freq_token
        self.cal = Bl.calendar_day(times)
        self.years = np.asarray(times.year)

    def __len__(self):
        return len(self.cells)

    def window(self, i):
        n, s, L, H = self.cells[i], self.starts[i], self.context, self.horizon
        past, fut = self.x_in[n, s - L:s].copy(), self.x_target[n, s:s + H].copy()
        if self.anom_tables is not None:
            tab = self.anom_tables[self.years[s]][n]
            past -= tab[self.cal[s - L:s]]
            fut -= tab[self.cal[s:s + H]]
        return past, fut

    def __getitem__(self, i):
        import torch
        past, fut = self.window(i)
        mask = np.isfinite(fut)
        item = {"past_values": torch.from_numpy(past[:, None]),
                "future_values": torch.from_numpy(np.where(mask, fut, 0.0).astype(np.float32)[:, None]),
                "future_observed_mask": torch.from_numpy(mask[:, None])}
        if self.freq_token is not None:
            item["freq_token"] = torch.tensor(self.freq_token, dtype=torch.long)
        return item
