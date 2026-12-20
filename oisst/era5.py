"""ERA5 daily weather covariates at the 1,579 evaluation cells.

Source: the CDS dataset `derived-era5-single-levels-daily-statistics` (ERA5 hourly data aggregated to UTC
days on the server). Plan and design decisions: docs/era5_covariates_plan.md.

* One CDS request = one (variable, statistic, year): about 365 cost units against a limit of 400.
* Requests are sent strictly one at a time (ECMWF disables accounts that submit in parallel).
* Each download is reduced to the cells immediately (`to_points`) and the box file is deleted, so only
  small per-(variable, year) point files are kept: data/era5/points/<name>.<year>.nc, dims (time, loc).
* Fluxes are the daily mean of ERA5's mean-rate variables, in W m-2, positive downward. Day D covers
  D 00:00 to D+1 00:00 UTC, the same UTC day as OISST.

    from oisst import era5
    ds = era5.load_era5(["t2m_mean", "net_heat_flux"], "2020-01-01", "2026-02-28")   # (loc, time)
"""
import datetime as dt
import logging
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .config import ROOT, load_config

DATASET = "derived-era5-single-levels-daily-statistics"

# name -> (CDS variable, daily statistic). `name` is used for file names and as the covariate name.
# Listed in download priority order (download() fetches one variable for every year before the next).
REQUESTS = {
    "t2m_mean": ("2m_temperature", "daily_mean"),
    "u10_mean": ("10m_u_component_of_wind", "daily_mean"),
    "v10_mean": ("10m_v_component_of_wind", "daily_mean"),
    "sw_net_mean": ("mean_surface_net_short_wave_radiation_flux", "daily_mean"),
    "lw_net_mean": ("mean_surface_net_long_wave_radiation_flux", "daily_mean"),
    "shf_mean": ("mean_surface_sensible_heat_flux", "daily_mean"),
    "lhf_mean": ("mean_surface_latent_heat_flux", "daily_mean"),
    "t2m_min": ("2m_temperature", "daily_minimum"),
    "t2m_max": ("2m_temperature", "daily_maximum"),
}
FLUX_TERMS = ["sw_net_mean", "lw_net_mean", "shf_mean", "lhf_mean"]
# Derived covariates built by load_era5 from the downloaded ones.
DERIVED = {
    "net_heat_flux": FLUX_TERMS,                   # W m-2 into the surface (ice or ocean)
    "wind_speed_of_mean": ["u10_mean", "v10_mean"],  # |daily-mean vector|, NOT the daily-mean speed
}

log = logging.getLogger("era5")


# --------------------------------------------------------------------------- locations and paths

def era5_config(config=None):
    cfg = load_config(config)
    e = dict(cfg.get("era5") or {})
    e.setdefault("area", [90, -180, 60, 180])
    e.setdefault("start", "2020-01-01")
    e.setdefault("end", "2026-02-28")
    e.setdefault("pause_seconds", 10)
    e.setdefault("first_test_year", 2021)
    for key, default in [("raw", "data/era5/raw"), ("points", "data/era5/points")]:
        p = Path(e.get(key, default))
        e[key] = p if p.is_absolute() else ROOT / p
    e["locations"] = ROOT / e.get("locations", "data/processed/locations_1579.csv")
    return e


def load_locations(config=None):
    """The frozen evaluation cells (loc, lat_idx, lon_idx, lat, lon, weight); same order as the results files."""
    return pd.read_csv(era5_config(config)["locations"])


def points_path(name, year, config=None):
    return era5_config(config)["points"] / f"{name}.{year}.nc"


def year_months(year, start, end):
    """Months of `year` inside [start, end]. Requests ask for whole months; days past `end` are trimmed later."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return [m for m in range(1, 13)
            if pd.Timestamp(year, m, 1) <= end and pd.Timestamp(year, m, 1) + pd.offsets.MonthEnd(0) >= start]


# --------------------------------------------------------------------------- interpolation

def to_points(field, lat, lon):
    """Bilinear interpolation of a regular lat/lon field to points, with longitude wrap-around.

    field: DataArray (time, latitude, longitude) on a regular grid (any latitude order, longitudes covering
    the full circle). lat, lon: point coordinates (degrees; lon in -180..180). Returns float32 (time, loc).
    For OISST cell centres (x.125) on the ERA5 grid (x.00) every weight is 0.25: the mean of 4 nodes.
    """
    field = field.sortby("latitude")
    glat, glon = field.latitude.values, field.longitude.values
    dlat, dlon = np.diff(glat), np.diff(glon)
    assert np.allclose(dlat, dlat[0]) and np.allclose(dlon, dlon[0]), "grid must be regular"
    dlat, dlon, nlon = dlat[0], dlon[0], len(glon)
    assert np.isclose(nlon * dlon, 360.0), "longitudes must cover the full circle"
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)

    fi = (lat - glat[0]) / dlat
    i0 = np.floor(fi).astype(int)
    wi = fi - i0
    top = i0 == len(glat) - 1                      # point exactly on the last row
    i0[top], wi[top] = i0[top] - 1, 1.0
    assert (i0 >= 0).all() and (i0 + 1 < len(glat)).all(), "points outside the latitude range of the field"

    fj = ((lon - glon[0]) % 360.0) / dlon
    j0 = np.floor(fj).astype(int) % nlon
    wj = fj - np.floor(fj)
    j1 = (j0 + 1) % nlon

    v = field.values                               # (time, lat, lon)
    out = ((1 - wi) * (1 - wj) * v[:, i0, j0] + (1 - wi) * wj * v[:, i0, j1]
           + wi * (1 - wj) * v[:, i0 + 1, j0] + wi * wj * v[:, i0 + 1, j1])
    return out.astype(np.float32)


# --------------------------------------------------------------------------- download

def _open_download(target, workdir):
    """Open the single netCDF in a CDS download (a bare .nc, or a zip holding one)."""
    if zipfile.is_zipfile(target):
        with zipfile.ZipFile(target) as z:
            names = [n for n in z.namelist() if n.endswith(".nc")]
            assert len(names) == 1, f"expected one netCDF in {target}, got {z.namelist()}"
            z.extract(names[0], workdir)
        return xr.open_dataset(workdir / names[0], engine="netcdf4")
    return xr.open_dataset(target, engine="netcdf4")


def fetch_points(client, name, year, cfg, locs):
    """Download one (variable, statistic, year), interpolate to the cells, write the points file."""
    variable, statistic = REQUESTS[name]
    months = year_months(year, cfg["start"], cfg["end"])
    request = {
        "product_type": "reanalysis",
        "variable": [variable],
        "year": str(year),
        "month": [f"{m:02d}" for m in months],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "daily_statistic": statistic,
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": cfg["area"],
    }
    workdir = cfg["raw"] / f"{name}.{year}"        # a fresh directory per download
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    try:
        target = workdir / "download.nc"
        client.retrieve(DATASET, request, str(target))
        with _open_download(target, workdir) as ds:
            (short,) = list(ds.data_vars)
            da = ds[short].rename(valid_time="time") if "valid_time" in ds[short].dims else ds[short]
            da = da.sel(time=slice(cfg["start"], cfg["end"])).load()
            values = to_points(da, locs.lat.values, locs.lon.values)
            attrs = {k: da.attrs[k] for k in ("units", "long_name") if k in da.attrs}
        times = pd.DatetimeIndex(da.time.values)
        assert (times == pd.date_range(times[0], periods=len(times), freq="D")).all(), "time axis not daily"
        assert np.isfinite(values).all(), f"NaN in {name} {year}"
        out = xr.DataArray(
            values, dims=("time", "loc"), name=name,
            coords={"time": times, "loc": locs["loc"].values, "lat": ("loc", locs.lat.values),
                    "lon": ("loc", locs.lon.values)},
            attrs={**attrs, "era5_variable": variable, "era5_short_name": short, "daily_statistic": statistic,
                   "time_zone": "UTC (day D = D 00:00 to D+1 00:00)", "source": DATASET,
                   "interpolation": "bilinear to OISST cell centres (= mean of 4 ERA5 nodes)",
                   "downloaded": dt.datetime.now().isoformat(timespec="seconds")})
        path = points_path(name, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_netcdf(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)     # appears only when complete
        return path
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def wait_until_idle(poll_seconds=60):
    """Block while any of this account's CDS requests is queued or running.

    Called before the first request, so a restarted downloader never overlaps a request left in flight by a
    previous run (ECMWF disables accounts that run requests in parallel). Once that request finishes, the
    identical resubmission is served from the CDS cache.
    """
    import os
    from ecmwf.datastores import Client
    rc = dict(line.split(":", 1) for line in open(os.path.expanduser("~/.cdsapirc")) if ":" in line)
    client = Client(url=rc["url"].strip(), key=rc["key"].strip())
    while True:
        jobs = client.get_jobs(limit=20).json.get("jobs", [])
        busy = [j["jobID"] for j in jobs if j.get("status") in ("accepted", "running")]
        if not busy:
            return
        log.info("waiting for %d CDS request(s) still in flight: %s", len(busy), ", ".join(b[:8] for b in busy))
        time.sleep(poll_seconds)


def year_order(cfg):
    """Default download order of years: the context years before the test period, newest first; then the test
    years, newest first; a partial final year (only needed for the oracle run's last leads) goes last."""
    first, last = pd.Timestamp(cfg["start"]).year, pd.Timestamp(cfg["end"]).year
    t0 = int(cfg["first_test_year"])
    context = [y for y in range(last, first - 1, -1) if y < t0]
    test = [y for y in range(last, first - 1, -1) if y >= t0 and len(year_months(y, cfg["start"], cfg["end"])) == 12]
    partial = [y for y in range(last, first - 1, -1) if y >= t0 and y not in test]
    return context + test + partial


def download(names=None, years=None, by="variable", retries=2, config=None):
    """Fetch every missing (name, year) points file, ONE REQUEST AT A TIME.

    Order: by="variable" fetches one covariate for every year before the next (so each covariate becomes
    usable as early as possible), in REQUESTS order; by="year" fetches all covariates of a year first. Years
    follow `years` as given, else year_order(cfg) (pre-test context years first).

    Stops at once if the account is disabled (403); otherwise retries a failed request after a pause and
    moves on. Returns the list of (name, year) that still failed.
    """
    import cdsapi
    cfg = era5_config(config)
    locs = load_locations(config)
    names = list(names or REQUESTS)
    years = list(years) if years else year_order(cfg)
    pairs = [(n, y) for n in names for y in years] if by == "variable" else [(n, y) for y in years for n in names]
    todo = [(n, y) for n, y in pairs if not points_path(n, y, config).exists()]
    log.info("%d requests to do (%d already done)", len(todo), len(years) * len(names) - len(todo))
    if todo:
        wait_until_idle()
    client = cdsapi.Client(quiet=True, progress=False)
    failed = []
    for k, (name, year) in enumerate(todo, 1):
        for attempt in range(retries + 1):
            t0 = time.time()
            try:
                fetch_points(client, name, year, cfg, locs)
                log.info("[%d/%d] %s %d done in %.0f s", k, len(todo), name, year, time.time() - t0)
                break
            except Exception as e:  # noqa: BLE001 - log every failure and keep the batch going
                msg = str(e)
                log.warning("[%d/%d] %s %d attempt %d failed: %s", k, len(todo), name, year, attempt + 1, msg[:300])
                if "disabled" in msg.lower() or "licence" in msg.lower() or "license" in msg.lower():
                    log.error("account or licence problem; stopping without further requests")
                    return failed + [(n, y) for n, y in todo[k - 1:]]
                if attempt == retries:
                    failed.append((name, year))
                else:
                    time.sleep(120 * (attempt + 1))
        time.sleep(cfg["pause_seconds"])
    log.info("finished; %d failed: %s", len(failed), failed)
    return failed


# --------------------------------------------------------------------------- loading

def load_era5(names=None, t_begin=None, t_end=None, config=None):
    """ERA5 covariates at the cells as a Dataset of float32 (loc, time) variables.

    Temperatures are converted to degrees C. Derived names (DERIVED) are computed from their parts.
    """
    names = list(names or list(REQUESTS) + list(DERIVED))
    needed = sorted({p for n in names for p in DERIVED.get(n, [n])})
    out = {}
    for n in needed:
        files = sorted(era5_config(config)["points"].glob(f"{n}.*.nc"))
        if not files:
            raise FileNotFoundError(f"no ERA5 points files for {n}")
        da = xr.concat([xr.load_dataarray(f) for f in files], "time").sortby("time").sel(time=slice(t_begin, t_end))
        if da.attrs.get("units") == "K":
            da = (da - 273.15).assign_attrs(da.attrs, units="degC")
        out[n] = da
    times = pd.DatetimeIndex(out[needed[0]].time.values)
    assert (np.diff(times.values) == np.timedelta64(1, "D")).all(), "ERA5 time axis has gaps; download missing years"
    if "net_heat_flux" in names:
        out["net_heat_flux"] = sum(out[n] for n in FLUX_TERMS).assign_attrs(
            units="W m**-2", long_name="Net surface heat flux (SW + LW + sensible + latent), positive downward")
    if "wind_speed_of_mean" in names:
        out["wind_speed_of_mean"] = np.hypot(out["u10_mean"], out["v10_mean"]).assign_attrs(
            units="m s**-1", long_name="Speed of the daily-mean 10 m wind vector (not the daily-mean speed)")
    return xr.Dataset({n: out[n].transpose("loc", "time") for n in names})
