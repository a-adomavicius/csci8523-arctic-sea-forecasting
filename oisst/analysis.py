"""Shared helpers for exploring the regional OISST subsets: masks, areas, plotting."""
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

from . import open_product, open_static

EARTH_RADIUS_KM = 6371.0
ICE_EXTENT_THRESHOLD = 0.15  # standard: a cell counts toward extent if >= 15% ice


# --------------------------------------------------------------------------- data

def ocean_mask(config=None):
    """Boolean (lat, lon) mask, True over ocean (from lsmask.oisst: 1 ocean, 0 land)."""
    m = open_static("lsmask.oisst", config).lsmask.squeeze("time", drop=True)
    return (m == 1).load()


def cell_area_km2(da):
    """Area of each 0.25-degree grid cell (lat, lon) in km^2."""
    dlat = float(abs(da.lat[1] - da.lat[0]))
    dlon = np.deg2rad(float(abs(da.lon[1] - da.lon[0])))
    lat = np.deg2rad(da.lat)
    band = EARTH_RADIUS_KM**2 * dlon * (np.sin(lat + np.deg2rad(dlat / 2)) - np.sin(lat - np.deg2rad(dlat / 2)))
    return (band * xr.ones_like(da.lon)).transpose("lat", "lon").rename("cell_area")


def sea_ice(config=None):
    """Sea-ice concentration as a 0-1 fraction, 0 over open water and NaN over land.

    The source stores ice-free ocean as NaN (not 0) and labels the units "percent"
    although values are fractions; both are fixed here. Days with no ice data at all
    (48 days, e.g. the 1987-12-06..1988-01-10 satellite gap) stay entirely NaN.
    """
    ice = open_product("icec.day.mean", config).icec
    has_data = ice.notnull().any(("lat", "lon"))
    ice = ice.fillna(0).where(ocean_mask(config)).where(has_data)
    ice.attrs.update(units="fraction (0-1)", long_name="Sea ice concentration")
    return ice


def area_mean(da, area):
    """Area-weighted mean over (lat, lon), ignoring NaN cells."""
    return da.weighted(area.fillna(0)).mean(("lat", "lon"))


def cached(path, compute, recompute=False):
    """Load a derived Dataset from path, or compute() it, save it there and return it.

    The heavy reductions read the full ~7 GB record; caching lets plot tweaks rerun fast.
    """
    from pathlib import Path
    path = Path(path)
    if path.exists() and not recompute:
        return xr.load_dataset(path)
    from dask.diagnostics import ProgressBar
    with ProgressBar():
        ds = compute().compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return ds


def linear_trend(da, dim="year"):
    """Least-squares slope along dim (units per step of dim) and the fit's intercept."""
    fit = da.polyfit(dim, deg=1, skipna=True).polyfit_coefficients
    return fit.sel(degree=1, drop=True), fit.sel(degree=0, drop=True)


# ----------------------------------------------------------------------- styling
# Reference palette (dataviz skill): light surface, recessive chrome, fixed series order.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
LAND = "#dcdbd5"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

BLUE_STEPS = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
              "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP_BLUE = LinearSegmentedColormap.from_list("seq_blue", BLUE_STEPS)
CMAP_ORANGE = LinearSegmentedColormap.from_list("seq_orange", ["#fbe3d6", "#f5b896", "#eb6834", "#b8461b", "#7a2a0b"])
CMAP_DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f2a7a6", "#e34948", "#8f1f1f"])


def apply_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "lines.linewidth": 1.5, "legend.frameon": False, "legend.fontsize": 9,
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "savefig.dpi": 130, "savefig.bbox": "tight",
    })


def polar_axes(fig, *args, **kwargs):
    """North-polar view on matplotlib's polar axes: radius = 90 - lat, 0E at bottom."""
    ax = fig.add_subplot(*args, projection="polar", **kwargs)
    ax.set_theta_zero_location("S")
    ax.set_theta_direction(1)  # counter-clockwise: 90E to the right
    ax.set_rlim(0, 30)
    ax.set_rticks([10, 20, 30])
    ax.set_yticklabels(["80°N", "70°N", "60°N"], color=MUTED, fontsize=7.5)
    ax.set_rlabel_position(-22.5)
    ax.set_thetagrids(range(0, 360, 45), ["0°", "45°E", "90°E", "135°E", "180°", "135°W", "90°W", "45°W"],
                      color=INK_2, fontsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.spines["polar"].set_color(AXIS)
    return ax


def polar_map(ax, da, land=None, **pcolor_kwargs):
    """Draw a (lat, lon) field on polar axes from polar_axes(); land shaded if given."""
    lon_edges = np.deg2rad(np.append(da.lon.values - 0.125, da.lon.values[-1] + 0.125))
    r_edges = 90 - np.append(da.lat.values - 0.125, da.lat.values[-1] + 0.125)
    if land is not None:
        ax.pcolormesh(lon_edges, r_edges, np.where(land, 1.0, np.nan), cmap=LinearSegmentedColormap.from_list(
            "land", [LAND, LAND]), shading="flat", rasterized=True)
    pcolor_kwargs.setdefault("shading", "flat")
    mesh = ax.pcolormesh(lon_edges, r_edges, da.values, rasterized=True, **pcolor_kwargs)
    ax.set_rlim(0, 30)
    return mesh
