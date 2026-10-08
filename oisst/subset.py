"""Spatial/temporal subsetting of OISST files."""
from pathlib import Path

import numpy as np
import xarray as xr


def _to360(lon):
    return lon % 360


def select_region(ds, region):
    """Crop ds (native lon 0..360, lat ascending) to the configured box."""
    ds = ds.sel(lat=slice(region["lat_min"], region["lat_max"]))

    full_globe = region["lon_max"] - region["lon_min"] >= 360
    lo, hi = _to360(region["lon_min"]), _to360(region["lon_max"])
    if full_globe:
        pass
    elif lo <= hi:
        ds = ds.sel(lon=slice(lo, hi))
    else:  # box crosses the 0/360 seam in native coordinates
        ds = xr.concat([ds.sel(lon=slice(lo, 360)), ds.sel(lon=slice(0, hi))], dim="lon")

    if region.get("time_start") or region.get("time_end"):
        ds = ds.sel(time=slice(region.get("time_start"), region.get("time_end")))

    if region.get("lon_180", True):
        ds = ds.assign_coords(lon=((ds.lon + 180) % 360) - 180)
        # Sort to -180..180 order, except for a box spanning the antimeridian,
        # which stays contiguous (e.g. 170..180, -180..-170).
        lon = ds.lon.values
        if full_globe or np.all(np.diff(lon) > 0):
            ds = ds.sortby("lon")
    return ds


def _encoding(ds):
    return {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}


def subset_file(src: Path, dest: Path, region):
    """Write the regional subset of one yearly file. Returns dest (or None if empty)."""
    with xr.open_dataset(src) as ds:
        sub = select_region(ds, region)
        if sub.sizes.get("time", 0) == 0 or sub.sizes["lat"] == 0 or sub.sizes["lon"] == 0:
            return None
        sub = sub.load()
    sub.attrs["subset_region"] = str({k: region[k] for k in ("lat_min", "lat_max", "lon_min", "lon_max")})
    sub.attrs["subset_source"] = src.name
    tmp = dest.with_suffix(".tmp.nc")
    sub.to_netcdf(tmp, encoding=_encoding(sub))
    tmp.replace(dest)
    return dest


def merge_subsets(files, dest: Path):
    """Concatenate per-year subsets along time into a single file."""
    files = sorted(files)
    with xr.open_mfdataset(files, combine="by_coords") as ds:
        ds = ds.sortby("time")
        # Drop duplicate days, if any, keeping the last occurrence.
        _, idx = np.unique(ds.time.values[::-1], return_index=True)
        ds = ds.isel(time=np.sort(len(ds.time) - 1 - idx))
        ds.attrs["subset_source"] = f"{len(files)} yearly files"
        tmp = dest.with_suffix(".tmp.nc")
        ds.to_netcdf(tmp, encoding=_encoding(ds))
    tmp.replace(dest)
    return dest
