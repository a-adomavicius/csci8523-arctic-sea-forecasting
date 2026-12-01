#!/bin/bash -l
# Run a grid of TTM fine-tuning experiments as a Slurm array: task i runs the i-th experiment of the grid file
# through notebooks/ttm_finetune_arctic.ipynb (its parameters cell is overridden; the notebook is not modified).
#
# Submit from the repository root (0-8 = the 9 experiments in the default grid; %4 = at most 4 at a time):
#     sbatch --array=0-8%4 scripts/run_ttm_finetune.sbatch                       # scripts/ttm_finetune_grid.jsonl
#     sbatch --array=0-2 scripts/run_ttm_finetune.sbatch my_grid.jsonl            # your own grid
#     sbatch --array=0 scripts/run_ttm_finetune.sbatch - '{"EXPERIMENT": "x", "HOLDOUT_SECTOR": "atlantic"}'   # one ad-hoc run
# Watch:   squeue -u $USER      tail -f results/ttm_finetune/logs/ttm-finetune-<jobid>_<task>.out
#
# Outputs per experiment
#   results/ttm_finetune/<EXPERIMENT>_2021-2025_1579loc_261starts.nc   fine-tuned forecasts (+ settings, masks)
#   results/ttm_finetune/<EXPERIMENT>_2021-2025_scores.csv              scores vs zero-shot TTM and baselines
#   results/ttm_finetune/models/<EXPERIMENT>/<variable>/                fine-tuned weights
#   results/ttm_finetune/executed/ttm_finetune_arctic.<EXPERIMENT>.<jobid>.ipynb   executed notebook
#
# Resources: ~15-25 min per experiment on an A100 (data loading ~2.5 min, training a few minutes per variable,
# forecasting ~1 min); ~10 GB host RAM. Needs the zero-shot TTM results for the same start dates.
#SBATCH --job-name=ttm-finetune
#SBATCH --account=csci8523
#SBATCH --partition=a100-4,a100-8,msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/ttm_finetune/logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -d notebooks && -d oisst ]] || { echo "submit from the repository root (found: $PWD)"; exit 2; }

PROJECT=/projects/standard/csci8523/shared/adoma010
ENV=$PROJECT/envs/arctic-forecast
GRID=${1:-scripts/ttm_finetune_grid.jsonl}
TASK=${SLURM_ARRAY_TASK_ID:-0}
if [[ "$GRID" == "-" ]]; then
    PARAMS=$2
else
    PARAMS=$(grep -vE '^\s*(#|$)' "$GRID" | sed -n "$((TASK + 1))p")
fi
[[ -n "$PARAMS" ]] || { echo "no experiment $TASK in $GRID"; exit 2; }
NAME=$("$ENV/bin/python" -c 'import json, sys; print(json.loads(sys.argv[1])["EXPERIMENT"])' "$PARAMS")
OUT=results/ttm_finetune/executed/ttm_finetune_arctic.$NAME.${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}.ipynb

export HF_HOME=$PROJECT/hf_cache HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1

echo "job ${SLURM_JOB_ID:-local} (array ${SLURM_ARRAY_JOB_ID:-}-$TASK) on $(hostname), $(date): $PARAMS"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
"$ENV/bin/python" scripts/run_notebook.py notebooks/ttm_finetune_arctic.ipynb -o "$OUT" --kernel arctic-forecast --params-json "$PARAMS"
