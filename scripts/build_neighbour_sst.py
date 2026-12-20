"""Build data/processed/neighbour_sst_1579loc.nc: OISST SST at each evaluation cell's N/S/E/W neighbours ~100 km
away, for the whole record (see oisst/covariates.py). Reads every SST chunk once: a few minutes and ~2 GB RAM.

    python scripts/build_neighbour_sst.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from oisst import covariates as C  # noqa: E402

t0 = time.time()
ds = C.build_neighbour_sst()
status = ds.status.to_pandas()
print(f"wrote {C.NEIGHBOUR_FILE} in {time.time() - t0:.0f} s: {dict(ds.sizes)}")
print("neighbour status by direction:\n", status.apply(lambda s: s.value_counts()).fillna(0).astype(int))
d = ds.distance_km.values
print(f"distance km: median {np.nanmedian(d):.0f}, range {np.nanmin(d):.0f}-{np.nanmax(d):.0f}")
print(f"cells with >= 1 ocean neighbour: {(status == 'ocean').any(axis=1).sum()} of {len(status)}")
