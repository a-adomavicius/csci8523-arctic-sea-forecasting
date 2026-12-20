"""Covariates at the 1,579 evaluation cells, on the OISST daily time axis.

* Neighbouring-cell SST: for each cell, the OISST cells about `spacing_km` (default 100 km, the evaluation
  spacing) to the north, south, east and west. Adjacent 0.25-degree cells are nearly identical to the centre,
  so they would add little. A neighbour is NaN where it is land, or falls outside the 60-90N subset (south of
  the first row, or past the last row near the pole). Past-only use: their future values are observations.
  Built once with scripts/build_neighbour_sst.py -> data/processed/neighbour_sst_1579loc.nc.
* `era5_on_times`: ERA5 covariates (oisst.era5) reindexed onto given dates, NaN where not downloaded yet.

    from oisst import covariates as C
    nbr = C.load_neighbour_sst(times)          # (loc, direction, time) float32
    t2m = C.era5_on_times("t2m_mean", times)   # (loc, time) float32, degC
"""
import numpy as np
import pandas as pd
import xarray as xr

from . import analysis as A
from . import era5
from . import open_product
from .config import ROOT

DIRECTIONS = ["N", "S", "E", "W"]
NEIGHBOUR_FILE = ROOT / "data" / "processed" / "neighbour_sst_1579loc.nc"


def neighbour_indices(lat_idx, lon_idx, lat, nlon, spacing_km=100.0):
    """(ni, nj) of shape (loc, 4) in DIRECTIONS order; -1 where the neighbour is outside the grid.

    Steps match oisst.finetune.select_locations: lat_step rows (constant), lon_step columns at the centre's
    latitude. East/west wrap around in longitude; they are undefined if lon_step would exceed half the circle.
    """
    km_per_cell = 2 * np.pi * A.EARTH_RADIUS_KM / nlon
    lat_step = max(1, round(spacing_km / km_per_cell))
    li, lj = np.asarray(lat_idx), np.asarray(lon_idx)
    lon_step = np.maximum(1, np.round(spacing_km / (km_per_cell * np.cos(np.deg2rad(lat[li]))))).astype(int)
    ni = np.stack([li + lat_step, li - lat_step, li, li], axis=1)
    nj = np.stack([lj, lj, (lj + lon_step) % nlon, (lj - lon_step) % nlon], axis=1)
    bad = (ni < 0) | (ni >= len(lat))
    bad[:, 2:] |= (lon_step > nlon // 2)[:, None]
    ni[bad], nj[bad] = -1, -1
    return ni, nj


def great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(lon2 - lon1) / 2) ** 2
    return 2 * A.EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def build_neighbour_sst(path=NEIGHBOUR_FILE, spacing_km=100.0, t_begin=None, t_end=None):
    """Read OISST SST at every cell's 4 neighbours for the whole record and save (loc, direction, time)."""
    locs = era5.load_locations()
    sst = open_product("sst.day.mean").sst.sel(time=slice(t_begin, t_end))
    lat, lon = sst.lat.values, sst.lon.values
    ocean = A.ocean_mask().values
    ni, nj = neighbour_indices(locs.lat_idx.values, locs.lon_idx.values, lat, len(lon), spacing_km)
    valid = ni >= 0
    land = np.zeros_like(valid)
    land[valid] = ~ocean[ni[valid], nj[valid]]
    use = valid & ~land
    flat_i, flat_j = ni[use], nj[use]
    pts = dict(lat=xr.DataArray(flat_i, dims="p"), lon=xr.DataArray(flat_j, dims="p"))
    vals = sst.isel(**pts).values.astype(np.float32)                      # (time, p)
    out = np.full((len(locs), len(DIRECTIONS), len(sst.time)), np.nan, np.float32)
    out[use] = vals.T
    nlat = np.where(valid, lat[np.clip(ni, 0, None)], np.nan)
    nlon = np.where(valid, lon[np.clip(nj, 0, None)], np.nan)
    dist = great_circle_km(locs.lat.values[:, None], locs.lon.values[:, None], nlat, nlon)
    reason = np.where(~valid, "outside subset", np.where(land, "land", "ocean"))
    ds = xr.Dataset(
        {"sst": (("loc", "direction", "time"), out,
                 {"units": "degC", "long_name": "OISST SST at the neighbouring cell"})},
        coords={"loc": locs["loc"].values, "direction": DIRECTIONS, "time": sst.time.values,
                "lat": ("loc", locs.lat.values), "lon": ("loc", locs.lon.values),
                "neighbour_lat": (("loc", "direction"), nlat), "neighbour_lon": (("loc", "direction"), nlon),
                "distance_km": (("loc", "direction"), dist.astype(np.float32)),
                "status": (("loc", "direction"), reason.astype(str))},
        attrs={"spacing_km": spacing_km, "source": "NOAA OISST v2.1 sst.day.mean (data/subset)",
               "note": "NaN where the neighbour is land or outside the 60-90N subset; past-only covariate"})
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, encoding={"sst": {"zlib": True, "complevel": 1}})
    return ds


def load_neighbour_sst(times=None, path=NEIGHBOUR_FILE):
    """Neighbour SST as a (loc, direction, time) float32 DataArray, optionally reindexed onto `times`."""
    da = xr.load_dataset(path).sst
    return da if times is None else da.reindex(time=pd.DatetimeIndex(times))


def era5_on_times(name, times):
    """ERA5 covariate `name` (e.g. "t2m_mean") at the cells as (loc, time) float32 on `times`; NaN on days whose
    year is not downloaded yet. Temperatures in degC."""
    files = sorted(era5.era5_config()["points"].glob(f"{name}.*.nc"))
    if not files:
        raise FileNotFoundError(f"no ERA5 points files for {name}")
    da = xr.concat([xr.load_dataarray(f) for f in files], "time").sortby("time")
    if da.attrs.get("units") == "K":
        da = (da - 273.15).assign_attrs(da.attrs, units="degC")
    return da.reindex(time=pd.DatetimeIndex(times)).transpose("loc", "time").astype(np.float32)
