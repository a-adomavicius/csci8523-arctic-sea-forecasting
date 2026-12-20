#!/bin/bash -l
# Download the ERA5 daily covariates (scripts/download_era5.py) as a batch job, so it survives reboots of the
# interactive nodes and the end of editor/Claude sessions. MSI compute nodes have outbound internet.
#
# Submit from the repository root, ideally two at once: the second waits (singleton) and picks up where the
# first stopped if it hits the time limit or its node fails.
#     sbatch scripts/run_era5_download.sbatch; sbatch scripts/run_era5_download.sbatch
# Watch:   squeue -u $USER -n era5-download      tail -f data/era5/download.log
#          python scripts/download_era5.py --list
# Cancel:  scancel -n era5-download
#
# --dependency=singleton: Slurm runs at most one job named era5-download per user at a time, so CDS never
# sees parallel requests (ECMWF disables accounts that run them). The downloader also waits for any CDS
# request left in flight by an earlier run before it sends its first one, and skips finished files.
# Resources: one CPU waiting on the CDS queue; ~1 GB RAM to interpolate one variable-year.
#SBATCH --job-name=era5-download
#SBATCH --account=csci8523
#SBATCH --partition=msismall,agsmall,amdsmall
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=4-00:00:00
#SBATCH --dependency=singleton
#SBATCH --requeue
#SBATCH --output=data/era5/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -d oisst && -f scripts/download_era5.py ]] || { echo "submit from the repository root (found: $PWD)"; exit 2; }

ENV=/projects/standard/csci8523/shared/adoma010/envs/arctic-forecast
export PYTHONNOUSERSITE=1          # ignore packages in ~/.local

echo "$(date '+%F %T') slurm job ${SLURM_JOB_ID:-local} (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname)" >> data/era5/download.log
"$ENV/bin/python" scripts/download_era5.py "$@" >> data/era5/download.log 2>&1
