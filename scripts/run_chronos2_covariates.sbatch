#!/bin/bash -l
# Run notebooks/chronos2_covariates_arctic.ipynb unattended on a reserved A100: zero-shot Chronos-2 SST with
# ERA5 T2m and neighbouring-cell SST covariates, swept over context lengths (past-only and ORACLE runs).
#
# Submit from the repository root (extra arguments go to scripts/run_notebook.py as parameter overrides):
#     sbatch scripts/run_chronos2_covariates.sbatch                                   # defaults: 66 starts, ctx 512/2048/8192
#     sbatch scripts/run_chronos2_covariates.sbatch --param STARTS_EVERY=1 --param EXPERIMENT=final-weekly
#     sbatch scripts/run_chronos2_covariates.sbatch --param "CONTEXTS=[1024, 4096]"
# Watch:   squeue -u $USER      tail -f results/chronos2_covariates/logs/chronos2-covariates-<jobid>.out
#
# Outputs
#   results/chronos2_covariates/executed/chronos2_covariates_arctic.<jobid>.ipynb   executed copy (tables, figures)
#   results/chronos2_covariates/<EXPERIMENT>_2021-2025_1579loc_<K>starts.nc          CRPS per (cell, start, lead) + 3 quantiles per run
#   results/chronos2_covariates/<EXPERIMENT>_scores_<K>starts.csv                    score table
# The job uses the notebook as saved on disk when it starts.
#
# Resources: cost grows with context length and with the number of series per task (1 + covariates). Rough
# guide on an A100 for 66 starts: ctx8192 univariate ~6 min, +T2m ~12 min, +4 neighbours ~30 min; shorter
# contexts are much faster. The weekly set (261 starts) takes ~4x longer.
#SBATCH --job-name=chronos2-covariates
#SBATCH --account=csci8523
#SBATCH --partition=a100-4,a100-8,msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=results/chronos2_covariates/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -d notebooks && -d oisst ]] || { echo "submit from the repository root (found: $PWD)"; exit 2; }

PROJECT=/projects/standard/csci8523/shared/adoma010
ENV=$PROJECT/envs/arctic-forecast
NOTEBOOK=notebooks/chronos2_covariates_arctic.ipynb
OUT=results/chronos2_covariates/executed/$(basename "${NOTEBOOK%.ipynb}").${SLURM_JOB_ID:-local}.ipynb

export HF_HOME=$PROJECT/hf_cache   # model weights from the shared project cache, nothing written to ~
export HF_HUB_OFFLINE=1            # Chronos-2 is already cached; never block on the network
export PYTHONNOUSERSITE=1          # ignore packages in ~/.local

echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
"$ENV/bin/python" scripts/run_notebook.py "$NOTEBOOK" -o "$OUT" --kernel arctic-forecast "$@"
