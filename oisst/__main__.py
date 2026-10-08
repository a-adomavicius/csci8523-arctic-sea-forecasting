"""Command-line entry point.

    python -m oisst run        # download + subset each year (+ delete raw), then merge
    python -m oisst download   # only download global yearly files
    python -m oisst subset     # subset whatever raw files are present
    python -m oisst merge      # merge per-year subsets into one file
    python -m oisst list       # show which files would be fetched

Common options: --config PATH, --years 2020 2024, --products sst.day.mean sst.day.anom
"""
import argparse
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

from .config import load_config, raw_filename, subset_filename
from .download import download_file, remote_info
from .subset import merge_subsets, subset_file

# The netCDF/HDF5 C libraries are not thread-safe; serialize file processing.
_nc_lock = threading.Lock()


def jobs(cfg):
    src = cfg["source"]
    for product in src["products"]:
        for year in range(src["start_year"], src["end_year"] + 1):
            yield product, year
    for name in src.get("static_files") or []:
        yield name, None


def url_for(cfg, product, year):
    return f"{cfg['source']['base_url']}/{raw_filename(product, year)}"


def run_one(cfg, product, year, position, do_download=True, do_subset=True):
    paths, region = cfg["paths"], cfg["region"]
    raw = paths["raw"] / raw_filename(product, year)
    sub = paths["subset"] / subset_filename(cfg, product, year)
    url = url_for(cfg, product, year)

    modified = None
    if do_download:
        _, modified = remote_info(url, requests.Session())
        # Subset already built from the current remote version: nothing to do.
        if do_subset and sub.exists() and sub.stat().st_mtime >= modified - 1:
            return f"{sub.name}: up to date"
        download_file(url, raw, retries=cfg["download"]["retries"], position=position)

    if not do_subset:
        return f"{raw.name}: downloaded"
    if not raw.exists():
        return f"{raw.name}: missing, skipped"

    with _nc_lock:
        out = subset_file(raw, sub, region)
    if out is None:
        msg = f"{raw.name}: no data in region/time window"
    else:
        stamp = modified or raw.stat().st_mtime
        os.utime(out, (stamp, stamp))
        msg = f"{out.name}: written"
    if do_download and cfg["download"]["delete_raw_after_subset"]:
        raw.unlink(missing_ok=True)
    return msg


def run_all(cfg, do_download, do_subset):
    todo = list(jobs(cfg))
    workers = cfg["download"]["workers"] if do_download else 1
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(run_one, cfg, p, y, i % workers + 1, do_download, do_subset): (p, y)
            for i, (p, y) in enumerate(todo)
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc="files", position=0):
            p, y = futs[fut]
            try:
                tqdm.write(fut.result())
            except Exception as e:
                failures.append((p, y))
                tqdm.write(f"FAILED {p} {y}: {e}")
    if failures:
        print(f"\n{len(failures)} failed — rerun the same command to resume: {failures}")
    return not failures


def merge(cfg):
    region, src = cfg["region"], cfg["source"]
    for product in src["products"]:
        files = sorted(cfg["paths"]["subset"].glob(f"{product}.{region['name']}.*.nc"))
        files = [f for f in files if not f.name.endswith(".tmp.nc")]
        if not files:
            print(f"{product}: no subsets to merge")
            continue
        years = [int(f.stem.rsplit(".", 1)[1]) for f in files]
        dest = cfg["paths"]["processed"] / f"{product}.{region['name']}.{min(years)}-{max(years)}.nc"
        merge_subsets(files, dest)
        print(f"merged {len(files)} files -> {dest}")


def main():
    ap = argparse.ArgumentParser(prog="python -m oisst", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "download", "subset", "merge", "list"])
    ap.add_argument("--config")
    ap.add_argument("--years", nargs=2, type=int, metavar=("START", "END"))
    ap.add_argument("--products", nargs="+")
    ap.add_argument("--keep-raw", action="store_true", help="don't delete global files after subsetting")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.years:
        cfg["source"]["start_year"], cfg["source"]["end_year"] = args.years
    if args.products:
        cfg["source"]["products"] = args.products
    if args.keep_raw:
        cfg["download"]["delete_raw_after_subset"] = False

    if args.command == "list":
        for p, y in jobs(cfg):
            print(url_for(cfg, p, y))
    elif args.command == "download":
        run_all(cfg, do_download=True, do_subset=False)
    elif args.command == "subset":
        run_all(cfg, do_download=False, do_subset=True)
    elif args.command == "merge":
        merge(cfg)
    elif args.command == "run":
        if run_all(cfg, do_download=True, do_subset=True) and cfg["download"].get("merge_after_run"):
            merge(cfg)


if __name__ == "__main__":
    main()
