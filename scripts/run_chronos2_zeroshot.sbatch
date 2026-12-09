#!/bin/bash -l
# Run notebooks/chronos2_zeroshot_arctic.ipynb unattended on a reserved A100.
#
# Submit from the repository root:
#     sbatch scripts/run_chronos2_zeroshot.sbatch                 # the Chronos-2 notebook
#     sbatch scripts/run_chronos2_zeroshot.sbatch path/to/other.ipynb
# Watch:   squeue -u $USER      tail -f results/chronos2_zeroshot/logs/chronos2-zeroshot-<jobid>.out
# Cancel:  scancel <jobid>
#
# Outputs
#   results/chronos2_zeroshot/executed/<notebook>.<jobid>.ipynb   executed copy with every table and figure
#   results/chronos2_zeroshot/chronos2_zeroshot_<years>_...nc      forecasts + baselines (written by the notebook)
#   results/chronos2_zeroshot/logs/chronos2-zeroshot-<jobid>.out    progress log, one line per cell
# The source notebook is not modified, so you can keep editing it while the job runs (the job uses the
# version saved on disk when it starts).
#
# Resources: the default 2021-2025 weekly setup (261 start dates) takes ~2-2.5 h on an A100 and peaks at
# ~70 GB host RAM, ~8 GB GPU memory (the monthly setup, 60 starts: ~32 min, ~17 GB). Any A100 partition
# will do (Slurm takes whichever starts first). A100s are requested explicitly because Chronos runs in
# bfloat16, which the V100s in msigpu do not support. Avoid interactive-gpu for batch runs: jobs there can
# preempt other users.
#SBATCH --job-name=chronos2-zeroshot
#SBATCH --account=csci8523
#SBATCH --partition=a100-4,a100-8,msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --output=results/chronos2_zeroshot/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -d notebooks && -d oisst ]] || { echo "submit from the repository root (found: $PWD)"; exit 2; }

PROJECT=/projects/standard/csci8523/shared/adoma010
ENV=$PROJECT/envs/arctic-forecast
NOTEBOOK=${1:-notebooks/chronos2_zeroshot_arctic.ipynb}
OUT=results/chronos2_zeroshot/executed/$(basename "${NOTEBOOK%.ipynb}").${SLURM_JOB_ID:-local}.ipynb

export HF_HOME=$PROJECT/hf_cache   # model weights from the shared project cache, nothing written to ~
export HF_HUB_OFFLINE=1            # Chronos-2 is already cached; never block on the network
export PYTHONNOUSERSITE=1          # ignore packages in ~/.local

echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
"$ENV/bin/python" scripts/run_notebook.py "$NOTEBOOK" -o "$OUT" --kernel arctic-forecast
