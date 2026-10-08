from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key, rel in cfg["paths"].items():
        p = Path(rel)
        cfg["paths"][key] = p if p.is_absolute() else ROOT / p
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    return cfg


def raw_filename(product, year=None):
    """Yearly files are <product>.<year>.nc; static files (year=None) are <product>.nc."""
    return f"{product}.{year}.nc" if year else f"{product}.nc"


def subset_filename(cfg, product, year=None):
    region = cfg["region"]["name"]
    return f"{product}.{region}.{year}.nc" if year else f"{product}.{region}.nc"
