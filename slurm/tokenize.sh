#!/bin/bash
# One-time: tokenize a config's dataset to its tokenized_path on a CPU-only node (default: the TinyStories
# cache in $SCRATCH). A Hugging Face dataset needs the HF cache filled first (slurm/setup.sh --download on the
# login node); a "local:<corpus>" dataset needs its files in data/ (python -m moe.data). Submit from the repo root:
#
#   mkdir -p logs
#   sbatch slurm/tokenize.sh [config.json]
#
# slurm/submit.sh does this (and the downloads) for you.

#SBATCH --job-name=tokenize
#SBATCH --cpus-per-task=16         # datasets.map uses all of them (RunConfig.num_proc reads SLURM_CPUS_PER_TASK)
#SBATCH --mem=32G
#SBATCH --time=0-02:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/cluster_env.sh

python -u run.py --config "${1:-configs/dense_pt/dense_s0.json}" --tokenize
