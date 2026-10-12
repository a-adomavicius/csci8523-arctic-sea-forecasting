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


def _cell_edges(values, default_step=0.25):
    """Cell boundaries around evenly spaced cell centres (n centres -> n+1 edges)."""
    step = abs(values[1] - values[0]) if values.size > 1 else default_step
    return np.append(values - step / 2, values[-1] + step / 2)


def polar_map(ax, da, land=None, **pcolor_kwargs):
    """Draw a (lat, lon) field on polar axes from polar_axes(); land shaded if given."""
    lon_edges = np.deg2rad(_cell_edges(da.lon.values))
    r_edges = 90 - _cell_edges(da.lat.values)
    if land is not None:
        ax.pcolormesh(lon_edges, r_edges, np.where(land, 1.0, np.nan), cmap=LinearSegmentedColormap.from_list(
            "land", [LAND, LAND]), shading="flat", rasterized=True)
    pcolor_kwargs.setdefault("shading", "flat")
    mesh = ax.pcolormesh(lon_edges, r_edges, da.values, rasterized=True, **pcolor_kwargs)
    ax.set_rlim(0, 30)
    return mesh


# -------------------------------------------------------------------- geo maps
# Coastlines and borders come from Natural Earth via cartopy, which caches the
# shapefiles under cartopy.config["data_dir"] and downloads any it is missing.

def _circle_path():
    """Unit circle in axes coordinates, for clipping a full-longitude polar map."""
    import matplotlib.path as mpath
    theta = np.linspace(0, 2 * np.pi, 200)
    return mpath.Path(np.column_stack([np.sin(theta), np.cos(theta)]) * 0.5 + 0.5)


def extent_of(obj, pad=0.0):
    """(lon_min, lon_max, lat_min, lat_max) covering the cells of a (lat, lon) field."""
    lon, lat = _cell_edges(obj.lon.values), _cell_edges(obj.lat.values)
    return (lon.min() - pad, lon.max() + pad, lat.min() - pad, lat.max() + pad)


def geo_axes(fig, *args, extent, projection=None, resolution=None, linewidth=0.5,
             land=True, borders=True, lakes=True, labels=True, **kwargs):
    """Cartopy axes over a lon/lat box, with land fill, coastlines and country borders.

    extent is (lon_min, lon_max, lat_min, lat_max) in degrees, e.g. from extent_of();
    lon_min > lon_max crosses the antimeridian. Positional args after fig go to
    fig.add_subplot, so geo_axes(fig, 2, 3, 4, extent=...) places a panel in a grid.

    Coastlines and borders are drawn as thin lines on top of everything else, so they
    stay readable over the data; linewidth sets their weight. The projection defaults
    to a box-centred PlateCarree, and to NorthPolarStereo for boxes wider than 100
    degrees, where PlateCarree stretches the high Arctic beyond use. Natural Earth
    resolution defaults to 10m for boxes up to 40 degrees wide, else 50m.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    lon_min, lon_max, lat_min, lat_max = extent
    if lon_min > lon_max:  # antimeridian-crossing box: carry on past 180
        lon_max += 360
    lon_c, lat_c = (lon_min + lon_max) / 2, (lat_min + lat_max) / 2
    if projection is None:
        projection = (ccrs.NorthPolarStereo(central_longitude=lon_c) if lon_max - lon_min > 100
                      else ccrs.PlateCarree(central_longitude=lon_c))
    if resolution is None:
        resolution = "10m" if max(lon_max - lon_min, lat_max - lat_min) <= 40 else "50m"

    ax = fig.add_subplot(*args, projection=projection, **kwargs)
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    if isinstance(projection, ccrs.PlateCarree):
        # A degree of longitude is only cos(lat) as wide as a degree of latitude, so
        # without this the Arctic comes out stretched several times too wide.
        ax.set_aspect(1 / np.cos(np.deg2rad(lat_c)))
    elif lon_max - lon_min >= 359:
        ax.set_boundary(_circle_path(), transform=ax.transAxes)  # full ring: clip to the circle
    # Layers, bottom to top: land fill (land cells are NaN in the data, so it shows
    # through), the data mesh at zorder 1, gridlines, then the geography outlines.
    # land=False leaves land unfilled, so only the outlines below mark it.
    if land:
        ax.add_feature(cfeature.LAND.with_scale(resolution), facecolor=LAND, edgecolor="none", zorder=0.5)
        if lakes:  # lakes cut out of the land fill; nothing to cut out without one
            ax.add_feature(cfeature.LAKES.with_scale(resolution), facecolor=SURFACE,
                           edgecolor="none", zorder=2)

    gl = ax.gridlines(draw_labels=labels, color=GRID, linewidth=0.6, zorder=3)
    if isinstance(projection, ccrs.PlateCarree):
        from matplotlib.ticker import FixedLocator, MaxNLocator
        # Ticks are chosen on the continuous box but must be handed back in -180..180,
        # or a box carried past 180 gets no longitude labels at all.
        ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lon_min, lon_max)
        gl.xlocator = FixedLocator((ticks + 180) % 360 - 180)
        gl.ylocator = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    if labels:
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7.5, "color": MUTED}

    # Outlines last, above the data and the gridlines.
    if lakes:
        ax.add_feature(cfeature.LAKES.with_scale(resolution), facecolor="none",
                       edgecolor=INK_2, linewidth=linewidth * 0.7, zorder=4)
    if borders:
        ax.add_feature(cfeature.BORDERS.with_scale(resolution), edgecolor=MUTED,
                       linewidth=linewidth * 0.9, linestyle=(0, (4, 2)), zorder=4)
    ax.add_feature(cfeature.COASTLINE.with_scale(resolution), edgecolor=INK_2,
                   linewidth=linewidth, zorder=4)
    ax.spines["geo"].set(edgecolor=AXIS, linewidth=0.8)
    return ax


def geo_map(ax, da, **pcolor_kwargs):
    """Draw a (lat, lon) field on axes from geo_axes(); returns the QuadMesh."""
    import cartopy.crs as ccrs
    da = da.transpose("lat", "lon")
    pcolor_kwargs.setdefault("shading", "flat")
    pcolor_kwargs.setdefault("transform", ccrs.PlateCarree())
    pcolor_kwargs.setdefault("zorder", 1)
    return ax.pcolormesh(_cell_edges(da.lon.values), _cell_edges(da.lat.values), da.values,
                         rasterized=True, **pcolor_kwargs)
