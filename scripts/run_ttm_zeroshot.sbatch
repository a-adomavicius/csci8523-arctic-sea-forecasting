#!/bin/bash -l
# Run notebooks/ttm_zeroshot_arctic.ipynb unattended on a reserved A100 (same setup as run_chronos2_zeroshot.sbatch).
#
# Submit from the repository root:
#     sbatch scripts/run_ttm_zeroshot.sbatch                 # the TTM notebook
#     sbatch scripts/run_ttm_zeroshot.sbatch path/to/other.ipynb
# Watch:   squeue -u $USER      tail -f results/ttm_zeroshot/logs/ttm-zeroshot-<jobid>.out
# Cancel:  scancel <jobid>
#
# Outputs
#   results/ttm_zeroshot/executed/<notebook>.<jobid>.ipynb   executed copy with every table and figure
#   results/ttm_zeroshot/ttm_zeroshot_<years>_...nc      forecasts + baselines (written by the notebook)
#   results/ttm_zeroshot/logs/ttm-zeroshot-<jobid>.out    progress log, one line per cell
# The source notebook is not modified, so you can keep editing it while the job runs (the job uses the
# version saved on disk when it starts).
#
# Resources: the default 2021-2025 weekly setup (261 start dates) takes ~15 min, mostly data loading and the
# climatology; TTM inference itself is seconds. Peaks at ~30 GB host RAM, ~2 GB GPU memory. Any A100 partition
# will do (Slurm takes whichever starts first). Avoid interactive-gpu for batch runs: jobs there can
# preempt other users.
#SBATCH --job-name=ttm-zeroshot
#SBATCH --account=csci8523
#SBATCH --partition=a100-4,a100-8,msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=results/ttm_zeroshot/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -d notebooks && -d oisst ]] || { echo "submit from the repository root (found: $PWD)"; exit 2; }

PROJECT=/projects/standard/csci8523/shared/adoma010
ENV=$PROJECT/envs/arctic-forecast
NOTEBOOK=${1:-notebooks/ttm_zeroshot_arctic.ipynb}
OUT=results/ttm_zeroshot/executed/$(basename "${NOTEBOOK%.ipynb}").${SLURM_JOB_ID:-local}.ipynb

export HF_HOME=$PROJECT/hf_cache   # model weights from the shared project cache, nothing written to ~
export HF_HUB_OFFLINE=1            # both TTM revisions are already cached; never block on the network
export PYTHONNOUSERSITE=1          # ignore packages in ~/.local

echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
"$ENV/bin/python" scripts/run_notebook.py "$NOTEBOOK" -o "$OUT" --kernel arctic-forecast
