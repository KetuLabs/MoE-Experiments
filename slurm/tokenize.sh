#!/bin/bash
# One-time: tokenize the dataset to $SCRATCH/tinystories_tok256_eos on a CPU-only node.
# Needs the HF cache filled first (setup.sh --download on the login node). Submit from the repo root:
#
#   mkdir -p logs
#   sbatch slurm/tokenize.sh

#SBATCH --job-name=tokenize
#SBATCH --cpus-per-task=16         # datasets.map uses all of them (RunConfig.num_proc reads SLURM_CPUS_PER_TASK)
#SBATCH --mem=32G
#SBATCH --time=0-02:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster_env.sh

python -u run.py --config configs/smoke.json --tokenize
