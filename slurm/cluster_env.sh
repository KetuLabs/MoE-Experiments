# Source this (don't run it) to get the project's environment on an Alliance cluster:
#
#   source slurm/cluster_env.sh
#
# Use it in interactive shells, salloc sessions and every sbatch job script.
# The Jupyter kernel does the same thing through ~/envs/moe/bin/kernel.sh.

MOE_ENV_DIR="${MOE_ENV_DIR:-$HOME/envs/moe}"

# Make the `module` command available in non-interactive shells too.
if ! type module >/dev/null 2>&1; then
    source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
fi

module load StdEnv/2023 python/3.11 arrow    # arrow provides pyarrow (needed by datasets)
source "$MOE_ENV_DIR/bin/activate"

# Hugging Face cache on scratch (big files, and /home is slow and small).
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"
# Compute nodes have no internet: read models/datasets from the cache only.
# bash slurm/setup.sh --download fills the cache from the login node.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
# Avoid tokenizer-thread warnings/deadlocks with datasets.map(num_proc=...).
export TOKENIZERS_PARALLELISM=false
# Less GPU memory fragmentation with variable-length batches.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
