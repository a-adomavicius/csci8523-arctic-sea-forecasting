"""Execute a Jupyter notebook headless and save a copy with all outputs.

    python scripts/run_notebook.py notebooks/chronos2_zeroshot_arctic.ipynb -o out.ipynb --kernel arctic-forecast

The source notebook is not modified. Cells run in the notebook's own directory, as in Jupyter. Progress
(one line per cell, with timings) goes to stdout. If a cell fails, the copy is still written with every
output up to and including the error, and the script exits with status 1.

Parameters (papermill-style): `--param NAME=VALUE` (repeatable; VALUE is a Python literal, or a plain string)
and `--params-json '{"NAME": value, ...}'` add a cell of assignments right after the notebook's cell tagged
`parameters`, so they override its defaults:

    python scripts/run_notebook.py notebooks/ttm_finetune_arctic.ipynb --param EXPERIMENT=all-anomaly \
        --param "TARGET='anomaly'" --param "VARIABLES=['sst']"
"""
import argparse
import ast
import json
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("notebook", type=Path)
parser.add_argument("-o", "--output", type=Path, help="executed copy (default: <name>.executed.ipynb next to it)")
parser.add_argument("--kernel", default="arctic-forecast", help="Jupyter kernel name (see `jupyter kernelspec list`)")
parser.add_argument("--cell-timeout", type=int, default=None, help="seconds per cell (default: no limit)")
parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="override a parameter")
parser.add_argument("--params-json", default=None, help="JSON object of parameter overrides")
args = parser.parse_args()


def literal(v):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v  # a bare string such as all-anomaly


params = json.loads(args.params_json) if args.params_json else {}
for p in args.param:
    name, _, value = p.partition("=")
    params[name.strip()] = literal(value.strip())

src = args.notebook.resolve()
out = (args.output or src.with_name(f"{src.stem}.executed.ipynb")).resolve()
out.parent.mkdir(parents=True, exist_ok=True)
nb = nbformat.read(src, as_version=4)
if params:
    tagged = [i for i, c in enumerate(nb.cells) if "parameters" in c.get("metadata", {}).get("tags", [])]
    if not tagged:
        sys.exit(f"{src.name} has no cell tagged 'parameters' to override")
    cell = nbformat.v4.new_code_cell("# Injected by run_notebook.py\n" + "\n".join(f"{k} = {v!r}" for k, v in params.items()))
    cell.metadata["tags"] = ["injected-parameters"]
    nb.cells.insert(tagged[0] + 1, cell)
n_code = sum(c.cell_type == "code" for c in nb.cells)
t_start = time.time()
started = {}


def stamp():
    return time.strftime("%H:%M:%S") + f" (+{(time.time() - t_start) / 60:5.1f} min)"


def first_line(cell):
    return next((l for l in cell.source.splitlines() if l.strip()), "")[:70]


def on_start(cell, cell_index, **_):
    if cell.cell_type != "code":
        return
    started[cell_index] = time.time()
    print(f"{stamp()} cell {cell_index:3d} start: {first_line(cell)}", flush=True)


def on_done(cell, cell_index, **_):
    if cell_index not in started:
        return
    print(f"{stamp()} cell {cell_index:3d} done in {time.time() - started[cell_index]:6.1f} s", flush=True)


client = NotebookClient(nb, kernel_name=args.kernel, timeout=args.cell_timeout, record_timing=True,
                        resources={"metadata": {"path": str(src.parent)}},
                        on_cell_start=on_start, on_cell_executed=on_done)
print(f"{stamp()} executing {src} ({n_code} code cells) with kernel '{args.kernel}' -> {out}", flush=True)
if params:
    print(f"{stamp()} parameters: {params}", flush=True)
status = 0
try:
    client.execute()
    print(f"{stamp()} finished all cells", flush=True)
except CellExecutionError as err:
    status = 1
    print(f"{stamp()} FAILED:\n{err}", flush=True)
finally:
    nbformat.write(nb, out)
    print(f"{stamp()} wrote {out}", flush=True)
sys.exit(status)
