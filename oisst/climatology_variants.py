"""Warming-aware variants of the rolling climatology, scored in notebooks/climatology_variants.ipynb.

Every variant draws on the same pool as baselines.climatology_forecast: the `length` complete years before
the start year, each calendar day +- `window` days (Feb 29 uses Feb 28), so nothing on or after a
forecast's start is used. The variants differ only in how that pool is weighted or moved:

* window L   only the last L years (L = length reproduces the baseline exactly)
* ewm h      every year, weighted 0.5 ** (age / h); age 0 is the year before the start
* shift n    the whole pool, moved so its mean is the mean of the last n years (long-record spread,
             recent level)
* trend f    each year's samples moved along the cell's least-squares linear trend (slope x f) to the
             target day's year

Moved samples (shift, trend) are clipped to the variable's physical bounds. Quantiles use the weighted form
of NumPy's default ("linear") estimator, so equal weights give exactly np.quantile. Missing samples (days
before the record, the 1987-88 SIC gap) are skipped. Series are (N locations, T days) on a continuous
daily DatetimeIndex `t`, as in baselines.py.
"""
import multiprocessing as mp
import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import baselines as Bl

BOUNDS = {"sst": (-1.8, np.inf), "sic": (0.0, 1.0)}  # OISST's SST floor under ice; SIC is a fraction


@dataclass(frozen=True)
class Variant:
    kind: str     # "window", "ewm", "shift" or "trend"
    param: float  # years (window, ewm, shift) or slope factor (trend)

    @property
    def label(self):
        p = f"{self.param:g}"
        return {"window": f"window {p} yr", "ewm": f"ewm half-life {p} yr",
                "shift": f"shift to last {p} yr", "trend": f"trend x{p}"}[self.kind]


DEFAULT_VARIANTS = (
    [Variant("window", L) for L in (30, 25, 20, 15, 10, 5)]
    + [Variant("ewm", h) for h in (3, 5, 7, 10, 15)]
    + [Variant("shift", n) for n in (5, 10)]
    + [Variant("trend", f) for f in (1.0, 0.5)]
)


def year_weights(v, years, start_year):
    """Weight of each pool year (ascending `years`) for a forecast starting in start_year."""
    age = start_year - 1 - np.asarray(years)
    if v.kind == "window":
        return (age < v.param).astype(np.float64)
    if v.kind == "ewm":
        return 0.5 ** (age / v.param)
    return np.ones(len(age))


def transform(v, smp, years, target_year, bounds=(-np.inf, np.inf)):
    """Move the pool smp (N, years, days) for shift and trend variants; other kinds pass through."""
    if v.kind not in ("shift", "trend"):
        return smp
    years = np.asarray(years, np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells (none at ocean points) -> NaN
        if v.kind == "shift":
            recent = smp[:, years > years[-1] - v.param]
            out = smp + (np.nanmean(recent, (1, 2)) - np.nanmean(smp, (1, 2)))[:, None, None]
        else:
            ym = np.nanmean(smp, 2)                                   # (N, years) yearly means
            ok = np.isfinite(ym)
            ybar = np.nanmean(np.where(ok, years, np.nan), 1, keepdims=True)
            mbar = np.nanmean(ym, 1, keepdims=True)
            dy = np.where(ok, years - ybar, 0.0)
            dm = np.where(ok, ym - mbar, 0.0)
            b = (dy * dm).sum(1) / (dy * dy).sum(1)                   # OLS slope, units per year
            out = smp + (v.param * b)[:, None, None] * (target_year - years)[None, :, None]
    return np.clip(out, *bounds)


def weighted_mean(x, w):
    """Mean of each row of x (N, S) with weights w (S,), skipping NaN."""
    w = np.where(np.isfinite(x), w, 0.0)
    return (w * np.nan_to_num(x)).sum(1) / w.sum(1)


def weighted_quantile(x, w, q):
    """Quantiles q of each row of x (N, S) with weights w (S,) -> (N, len(q)).

    Weighted form of NumPy's "linear" estimator: sorted sample i sits at level (C_i - w_i) / (W - w_last),
    where C_i is the cumulative weight and w_last the weight of the largest sample; equal weights give
    i / (n - 1), i.e. np.quantile. NaN and zero-weight samples are ignored.
    """
    x = np.asarray(x, np.float64)
    q = np.asarray(q, np.float64)
    w = np.where(np.isfinite(x), np.broadcast_to(w, x.shape), 0.0)
    key = np.where(w > 0, x, np.inf)                                  # ignored samples sort last
    o = np.argsort(key, 1, kind="stable")
    xs, ws = np.take_along_axis(key, o, 1), np.take_along_axis(w, o, 1)
    nv = (ws > 0).sum(1)
    cw = np.cumsum(ws, 1)
    last = np.take_along_axis(ws, np.maximum(nv - 1, 0)[:, None], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (cw - ws) / (cw[:, -1:] - last)
    p[ws == 0] = np.inf
    k1 = np.clip((p[:, :, None] < q[None, None, :]).sum(1), 1, np.maximum(nv - 1, 1)[:, None])
    k0 = k1 - 1
    p0, p1 = np.take_along_axis(p, k0, 1), np.take_along_axis(p, k1, 1)
    x0, x1 = np.take_along_axis(xs, k0, 1), np.take_along_axis(xs, k1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.clip((q[None] - p0) / (p1 - p0), 0.0, 1.0)
    out = x0 + f * (x1 - x0)
    out[nv == 1] = xs[nv == 1, :1]
    out[nv == 0] = np.nan
    return out


_SHARED = {}  # inputs for the worker processes (inherited through fork, not pickled)


def _one_task(year, ks, r0, r1):
    """Starts ks (all in `year`) at locations r0:r1."""
    g = _SHARED
    x, t, variants, Q = g["x"][r0:r1], g["t"], g["variants"], g["quantiles"]
    N, T = x.shape
    s_idx = g["start_idx"][ks]
    target = s_idx[:, None] + np.arange(g["horizon"])[None]
    days, inv = np.unique(target, return_inverse=True)
    inv = inv.reshape(target.shape)
    first_start = np.full(len(days), np.iinfo(np.int64).max)          # earliest start using each target day
    np.minimum.at(first_start, inv.ravel(), np.repeat(s_idx, g["horizon"]))
    years = np.arange(year - g["length"], year)
    off = np.arange(-g["window"], g["window"] + 1)
    yw = {v: np.repeat(year_weights(v, years, year), len(off)) for v in variants}
    m_ = {v: np.empty((N, len(days)), np.float32) for v in variants}
    q_ = {v: np.empty((N, len(Q), len(days)), np.float32) for v in variants}
    for j, d in enumerate(t[days]):
        day = 28 if (d.month, d.day) == (2, 29) else d.day
        centres = np.array([(pd.Timestamp(y, d.month, day) - t[0]).days for y in years])
        idx = centres[:, None] + off                                   # (years, days); < 0 = before the record
        assert idx.max() < first_start[j], "a climatology sample falls on or after its forecast's start"
        smp = np.where((idx >= 0)[None], x[:, np.clip(idx, 0, None)], np.nan)
        for v in variants:
            s = transform(v, smp, years, d.year, g["bounds"]).reshape(N, -1)
            m_[v][:, j] = weighted_mean(s, yw[v])
            q_[v][:, :, j] = weighted_quantile(s, yw[v], Q)
    obs = None if g["obs"] is None else g["obs"][r0:r1][:, ks]
    pt = [int(np.argmin(np.abs(Q - lv))) for lv in g["point_levels"]]
    out = {}
    for i, v in enumerate(variants):
        qs = q_[v][:, :, inv].transpose(0, 2, 1, 3)                   # (N, k, Q, H)
        r = {"mean": m_[v][:, inv]}
        if obs is not None:
            r["crps"] = Bl.crps_quantiles(qs, obs, Q).astype(np.float32)
        if i == 0 and pt:
            r["points"] = qs[:, :, pt]                                 # (N, k, levels, H)
        if g["keep_quantiles"]:
            r["quantiles"] = qs
        out[v] = r
    return ks, r0, r1, out


def evaluate(x, t, start_idx, horizon, variants=DEFAULT_VARIANTS, obs=None, quantiles=Bl.QUANTILES,
             window=7, length=30, bounds=(-np.inf, np.inf), point_levels=(), keep_quantiles=False, workers=None):
    """Forecast every variant for every start (one task per start year and block of locations).

    x: (N, T) series on daily dates t; start_idx: (K,) first forecast day as an index into t; obs: optional
    (N, K, horizon) observations to score against. Returns {variant: {"mean": (N, K, H), "crps": (N, K, H)
    if obs is given, "points": (N, K, levels, H) for point_levels of variants[0], "quantiles": (N, K, Q, H)
    if keep_quantiles}}.
    """
    t = pd.DatetimeIndex(t)
    assert (np.diff(t.values) == np.timedelta64(1, "D")).all(), "time axis must be continuous daily"
    start_idx = np.asarray(start_idx)
    assert start_idx.max() + horizon <= len(t), "series too short for the last target day"
    variants = list(variants)
    _SHARED.update(x=x, t=t, start_idx=start_idx, horizon=horizon, variants=variants, obs=obs,
                   quantiles=np.asarray(quantiles), window=window, length=length, bounds=bounds,
                   point_levels=list(point_levels), keep_quantiles=keep_quantiles)
    start_years = t[start_idx].year
    years = np.unique(start_years)
    N, K = x.shape[0], len(start_idx)
    workers = workers or len(os.sched_getaffinity(0))
    n_blocks = min(N, -(-2 * workers // len(years))) if workers > 1 else 1   # ~2 tasks per worker
    edges = np.linspace(0, N, n_blocks + 1).astype(int)
    tasks = [(int(y), np.flatnonzero(start_years == y), int(a), int(b))
             for y in years for a, b in zip(edges[:-1], edges[1:])]
    try:
        if workers > 1:
            with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
                parts = pool.starmap(_one_task, tasks)
        else:
            parts = [_one_task(*a) for a in tasks]
    finally:
        _SHARED.clear()
    res = {}
    for v in variants:
        res[v] = {}
        for key, arr in parts[0][3][v].items():
            full = np.empty((N, K) + arr.shape[2:], arr.dtype)
            for ks, a, b, out in parts:
                full[a:b, ks] = out[v][key]
            res[v][key] = full
    return res
