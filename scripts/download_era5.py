"""Download ERA5 daily covariates at the 1,579 cells (see oisst/era5.py, docs/era5_covariates_plan.md).

Resumable: finished (variable, year) files are skipped. Requests go one at a time: one covariate for every
year before the next (pre-2021 context years first), unless --by year.
Run on a node with internet access, inside tmux or with nohup, from the repository root:

    nohup python scripts/download_era5.py > data/era5/download.log 2>&1 &
    python scripts/download_era5.py --list                  # what is done / to do
    python scripts/download_era5.py --years 2025 --names t2m_mean
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from oisst import era5  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--years", type=int, nargs="+", help="years to fetch (default: config era5 start..end)")
p.add_argument("--names", nargs="+", choices=list(era5.REQUESTS), help="covariates (default: all)")
p.add_argument("--by", choices=["variable", "year"], default="variable",
               help="variable: one covariate for all years first (default); year: all covariates of a year first")
p.add_argument("--list", action="store_true", help="show done/missing files and exit")
a = p.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("cdsapi").setLevel(logging.WARNING)
logging.getLogger("ecmwf").setLevel(logging.WARNING)
if a.list:
    cfg = era5.era5_config()
    years = a.years or range(pd.Timestamp(cfg["start"]).year, pd.Timestamp(cfg["end"]).year + 1)
    for y in sorted(years, reverse=True):
        row = " ".join("x" if era5.points_path(n, y).exists() else "." for n in (a.names or era5.REQUESTS))
        print(y, row)
    print("columns:", " ".join(a.names or era5.REQUESTS))
    sys.exit(0)
failed = era5.download(a.names, a.years, by=a.by)
sys.exit(1 if failed else 0)
