"""Baselines and scores shared by the zero-shot notebooks and the results analysis.

The climatology is a rolling window: a forecast that starts in year Y uses the `length` complete years
before Y (`clim_years_for`). Each calendar day is pooled with the days within +-`window` days of it, and
Feb 29 uses Feb 28. The "Rolling climatology" section of notebooks/chronos2_zeroshot_arctic.ipynb explains
the choice. Functions take plain NumPy arrays: series are (N locations, T days) on a continuous daily
DatetimeIndex `t`.
"""
import warnings

import numpy as np
import pandas as pd

REF_DAYS = pd.date_range("2001-01-01", periods=365)  # a non-leap year: one entry per calendar day
QUANTILES = np.array([0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                      0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99])  # Chronos-2's 21 levels


def calendar_day(t):
    """0..364 calendar-day index of each date; Feb 29 shares Feb 28's index."""
    t = pd.DatetimeIndex(t)
    doy = t.dayofyear.values - 1
    return np.where(t.is_leap_year & (doy >= 59), doy - 1, doy)


def clim_years_for(year, length=30):
    """Rolling climatology window for forecasts starting in `year`: the `length` complete years before it."""
    return (year - length, year - 1)


def clim_years_available(year, first_record_year, length=30):
    """clim_years_for(year), shortened so the +-window days fit inside a record starting in first_record_year."""
    first, last = clim_years_for(year, length)
    first = max(first, first_record_year + 1)
    if first > last:
        raise ValueError(f"no complete climatology year between the record start ({first_record_year}) and {year}")
    if last - first + 1 < length:
        print(f"note: climatology shortened to {first}-{last} ({last - first + 1} years; "
              f"the record starts in {first_record_year})")
    return first, last


def _centres(t, years, month, day):
    return t.get_indexer(pd.to_datetime([f"{y}-{month:02d}-{day:02d}" for y in range(years[0], years[1] + 1)]))


def clim_table(x, t, years, window=7):
    """(N, T) series on dates t -> (N, 365) mean of each calendar day +- window days over `years`."""
    t = pd.DatetimeIndex(t)
    assert (np.diff(t.values) == np.timedelta64(1, "D")).all(), "time axis must be continuous daily"
    offsets = np.arange(-window, window + 1)
    out = np.empty((x.shape[0], 365), np.float32)
    for c, d in enumerate(REF_DAYS):
        centres = _centres(t, years, d.month, d.day)
        idx = (centres[:, None] + offsets).ravel()
        assert (centres >= 0).all() and idx.min() >= 0 and idx.max() < len(t), \
            f"series does not cover {years} +- {window} days"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN calendar day (land) -> NaN
            out[:, c] = np.nanmean(x[:, idx], axis=1)
    return out


def damping_coefs(a, t, max_lead, years):
    """Least-squares b_h in a(t+h) ~ b_h * a(t) for h = 1..max_lead, fitted on anomalies a (N, T) within
    `years` -> (N, max_lead). b_h = 0 where the anomaly never varies (e.g. SST pinned at -1.8 C under ice)."""
    t = pd.DatetimeIndex(t)
    sel = np.flatnonzero((t.year >= years[0]) & (t.year <= years[1]))
    a = a[:, sel[0]:sel[-1] + 1]
    b = np.zeros((a.shape[0], max_lead), np.float32)
    for h in range(1, max_lead + 1):
        x0, x1 = a[:, :-h], a[:, h:]
        ok = np.isfinite(x0) & np.isfinite(x1)
        num = np.where(ok, x0 * x1, 0).sum(1, dtype=np.float64)
        den = np.where(ok, x0 * x0, 0).sum(1, dtype=np.float64)
        b[:, h - 1] = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)
    return b


def climatology_forecast(x, t, start_idx, target_idx, quantiles=QUANTILES, window=7, length=30):
    """Probabilistic rolling climatology.

    x: (N, T) series on dates t; start_idx: (K,) and target_idx: (K, leads) indices into t.
    Each start uses clim_years_for(its start year, length). Returns the sample mean (N, K, leads) and
    the sample quantiles (N, K, Q, leads). Asserts that every sample falls before its forecast's start.
    """
    t = pd.DatetimeIndex(t)
    N, (K, H) = x.shape[0], target_idx.shape
    mean = np.empty((N, K, H), np.float32)
    qs = np.empty((N, K, len(quantiles), H), np.float32)
    offsets = np.arange(-window, window + 1)
    start_years = t[start_idx].year
    for year in np.unique(start_years):
        ks = np.flatnonzero(start_years == year)
        years = clim_years_for(year, length)
        days, inv = np.unique(target_idx[ks], return_inverse=True)
        inv = inv.reshape(len(ks), H)
        m_ = np.empty((N, len(days)), np.float32)
        q_ = np.empty((N, len(quantiles), len(days)), np.float32)
        latest = np.empty(len(days), int)                     # last day sampled for each target day
        for j, d in enumerate(t[days]):
            day = 28 if (d.month, d.day) == (2, 29) else d.day
            centres = _centres(t, years, d.month, day)
            assert (centres - window >= 0).all(), "load more history for the climatology"
            idx = (centres[:, None] + offsets).ravel()
            latest[j] = idx.max()
            sample = x[:, idx]                                 # (N, years x (2 window + 1))
            nan = np.isnan(sample).any()
            m_[:, j] = np.nanmean(sample, 1) if nan else sample.mean(1)
            q_[:, :, j] = (np.nanquantile if nan else np.quantile)(sample, quantiles, axis=1).T
        assert (latest[inv].max(1) < start_idx[ks]).all(), "a climatology sample falls on or after its forecast's start"
        mean[:, ks] = m_[:, inv]
        qs[:, ks] = q_[:, :, inv].transpose(0, 2, 1, 3)
    return mean, qs


def crps_quantiles(qf, y, quantiles=QUANTILES):
    """CRPS of quantile forecasts by the trapezoid rule over the quantile levels (slightly underestimates
    the true CRPS). qf: (..., Q, leads), y: (..., leads) -> (..., leads)."""
    tw = np.zeros(len(quantiles))
    tw[:-1] += np.diff(quantiles) / 2
    tw[1:] += np.diff(quantiles) / 2
    d = y[..., None, :] - qf
    pinball = np.maximum(quantiles[:, None] * d, (quantiles[:, None] - 1) * d)
    return 2 * np.einsum("...ql,q->...l", pinball, tw)


def wmean(a, m, weight):
    """Area-weighted mean over (loc, start) of a (N, K, leads) array, ignoring NaN. m selects what to
    average: (N,) locations or (N, K) location-start pairs (e.g. regime == "seasonal ice")."""
    m = np.broadcast_to(m[:, None] if np.ndim(m) == 1 else m, a.shape[:2])
    w = np.broadcast_to((weight[:, None] * m)[..., None], a.shape)
    ok = np.isfinite(a)
    return (np.where(ok, a, 0) * w).sum((0, 1)) / (w * ok).sum((0, 1))
