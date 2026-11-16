#!/bin/bash
# Train one experiment. Submit from the repo root:
#
#   mkdir -p logs
#   sbatch slurm/train.sh configs/experiments/dense.json
#
# Any #SBATCH line can be overridden on the command line, e.g.
#   sbatch --time=0-12:00 --gpus=h100_2g.20gb:1 slurm/train.sh configs/experiments/dense.json
#
# Account: put `export SBATCH_ACCOUNT=def-<pi>` and `export SALLOC_ACCOUNT=def-<pi>` in ~/.bashrc
# (find yours with `sshare -U`), or pass --account=... here.

#SBATCH --job-name=moe
#SBATCH --gpus=h100_1g.10gb:1      # MIG slice; exact GPU names differ per cluster: sinfo -o "%G"
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-06:00             # days-hours:minutes. If it runs out, resubmit: training resumes.
#SBATCH --output=logs/%x-%j.out    # %x = job name, %j = job id

set -euo pipefail
CONFIG="${1:?usage: sbatch slurm/train.sh <config.json>}"

cd "$SLURM_SUBMIT_DIR"
source cluster_env.sh

echo "Job $SLURM_JOB_ID on $(hostname), config $CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u run.py --config "$CONFIG"
