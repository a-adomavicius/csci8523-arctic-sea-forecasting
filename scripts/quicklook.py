"""Quick sanity plots of a merged subset: time-mean map and area-mean time series.

    python scripts/quicklook.py data/processed/sst.day.mean.<region>.<years>.nc
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

path = Path(sys.argv[1])
ds = xr.open_dataset(path)
var = next(iter(ds.data_vars))
da = ds[var]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
da.mean("time").plot(ax=ax1, cmap="RdYlBu_r", cbar_kwargs={"label": da.attrs.get("units", "")})
ax1.set_title(f"Time-mean {var}")

# Area mean weighted by cos(latitude).
weights = np.cos(np.deg2rad(da.lat))
series = da.weighted(weights).mean(("lat", "lon"))
series.plot(ax=ax2, lw=0.6, color="#3b6ea8", label="daily")
if series.sizes["time"] > 400:
    series.resample(time="YS").mean().plot(ax=ax2, lw=2, color="#c0392b", drawstyle="steps-post", label="annual mean")
ax2.set_title("Area-weighted mean")
ax2.legend()

fig.tight_layout()
out = path.with_suffix(".png")
fig.savefig(out, dpi=120)
print(f"saved {out}")
