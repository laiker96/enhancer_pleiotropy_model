#!/usr/bin/env bash
#SBATCH --job-name=ian_proto_v2
#SBATCH --account=testers
#SBATCH --partition=rtx4070
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077

[[ -n ${SLURM_JOB_ID:-} ]] || { echo "Refusing to run outside Slurm"; exit 1; }
cd "${SLURM_SUBMIT_DIR:?}"

EXP="$PWD/experiments/four_fold_v2_20261205"
PYTHON="$PWD/runtime/venv/bin/python"

export PYTHONPATH="$EXP/code/src"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

cd "$EXP"

echo "=== Host & GPU ==="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

exec "$PYTHON" -u scan_proto_v2_cecar.py
