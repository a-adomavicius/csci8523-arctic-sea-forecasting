#!/bin/bash -l
# Fine-tune Chronos-2 (LoRA) on Arctic SST and forecast the 261 weekly 2021-2025 starts, by running
# notebooks/chronos2_finetune_arctic.ipynb unattended on an A100. One job = one model.
#
# Submit from the repository root (extra arguments go to scripts/run_notebook.py as parameter overrides).
# The two runs that belong together (same settings, with and without past ERA5 T2m):
#     sbatch scripts/run_chronos2_finetune.sbatch --param EXPERIMENT=ft-t2m
#     sbatch scripts/run_chronos2_finetune.sbatch --param EXPERIMENT=ft-univariate --param "COVARIATES=[]"
# Smoke test:
#     sbatch --time=00:30:00 scripts/run_chronos2_finetune.sbatch --param NUM_STEPS=60 --param EVAL_EVERY=20 \
#         --param MAX_CELLS=40 --param STARTS_EVERY=100
# Progress: results/chronos2_finetune/<EXPERIMENT>_training_log.csv (loss every 50 steps)
#
# Outputs in results/chronos2_finetune/
#   <EXPERIMENT>_2021-2025_1579loc_261starts.nc   CRPS and all 21 quantiles (same layout as chronos2_covariates/)
#   <EXPERIMENT>_scores_261starts.csv             score table
#   models/<EXPERIMENT>/finetuned-ckpt/           LoRA weights (best validation checkpoint)
#   executed/chronos2_finetune_arctic.<jobid>.ipynb
# The job uses the notebook as saved on disk when it starts.
#SBATCH --job-name=chronos2-finetune
#SBATCH --account=csci8523
#SBATCH --partition=a100-4,a100-8,msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=results/chronos2_finetune/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -d notebooks && -d oisst ]] || { echo "submit from the repository root (found: $PWD)"; exit 2; }

PROJECT=/projects/standard/csci8523/shared/adoma010
ENV=$PROJECT/envs/arctic-forecast
NOTEBOOK=notebooks/chronos2_finetune_arctic.ipynb
OUT=results/chronos2_finetune/executed/$(basename "${NOTEBOOK%.ipynb}").${SLURM_JOB_ID:-local}.ipynb
mkdir -p "$(dirname "$OUT")"

export HF_HOME=$PROJECT/hf_cache   # model weights from the shared project cache, nothing written to ~
export HF_HUB_OFFLINE=1            # Chronos-2 is already cached; never block on the network
export PYTHONNOUSERSITE=1          # ignore packages in ~/.local

echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
"$ENV/bin/python" scripts/run_notebook.py "$NOTEBOOK" -o "$OUT" --kernel arctic-forecast "$@"
