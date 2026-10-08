"""Download and subset NOAA OI SST V2 High Resolution data."""
import xarray as xr

from .config import load_config, subset_filename


def open_product(product, config=None, **kwargs):
    """Open all per-year regional subsets of a product as one lazy dataset.

    >>> import oisst
    >>> sst = oisst.open_product("sst.day.mean")
    >>> ice = oisst.open_product("icec.day.mean")
    """
    cfg = load_config(config)
    files = sorted(
        f for f in cfg["paths"]["subset"].glob(f"{product}.{cfg['region']['name']}.*.nc")
        if f.stem.rsplit(".", 1)[1].isdigit()
    )
    if not files:
        raise FileNotFoundError(f"no subsets for {product} in {cfg['paths']['subset']}")
    # Files are stored one day per HDF5 chunk; read ~quarter-year dask chunks instead
    # of 16k tiny ones so whole-record computations stay fast and memory-bounded.
    kwargs.setdefault("chunks", {"time": 92})
    return xr.open_mfdataset(files, combine="by_coords", **kwargs)


def open_static(name, config=None):
    """Open a regional subset of a static file, e.g. open_static("lsmask.oisst")."""
    cfg = load_config(config)
    return xr.open_dataset(cfg["paths"]["subset"] / subset_filename(cfg, name))
