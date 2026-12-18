#!/bin/bash
# Run every config in a folder as one job array (one GPU job per config, in parallel).
# Submit from the repo root; the --array range must cover the number of configs:
#
#   mkdir -p logs
#   N=$(find configs/load_balancing -maxdepth 1 -type f -name '*.json' | wc -l)
#   sbatch --array=0-$((N - 1)) slurm/array.sh configs/load_balancing
#
# Task i trains the i-th non-symlink config in sorted order. Resubmitting the same array resumes
# unfinished runs (finished ones just re-evaluate and exit quickly).
# Account: see slurm/train.sh.

#SBATCH --job-name=moe-array
#SBATCH --gpus=h100_1g.10gb:1      # per task; exact GPU names differ per cluster: sinfo -o "%G"
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-06:00
#SBATCH --output=logs/%x-%A_%a.out # %A = array job id, %a = task index

set -euo pipefail
CONFIG_DIR="${1:?usage: sbatch --array=0-N slurm/array.sh <config dir>}"

cd "$SLURM_SUBMIT_DIR"
source slurm/cluster_env.sh

# Skip symlinks (used to alias configs already run from another folder).
CONFIGS=($(find "${CONFIG_DIR%/}" -maxdepth 1 -type f -name '*.json' | LC_ALL=C sort))
CONFIG="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"

echo "Task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID on $(hostname), config $CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u run.py --config "$CONFIG"
