#!/bin/bash
#SBATCH --job-name=h2o-auger-fci
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../../.venv/bin/activate

qsceom --config input/config.yaml --output output
