#!/bin/bash
# Everything from "the data isn't here yet" to a running job array, in one command. Run it on the
# LOGIN node (it has internet; compute nodes don't), from anywhere inside the repo:
#
#   bash slurm/submit.sh configs/multi_domain_dense                 # a folder: one job array
#   bash slurm/submit.sh configs/multi_domain_dense/mixed_s0.json   # a single config
#   bash slurm/submit.sh --dry-run configs/multi_domain_dense       # only print what it would do
#
# 1. Reads the configs and finds what they still need (python -m moe.prepare):
#    corpora missing from data/ (a config's "dataset_name": "local:<corpus>" or "local:mixed"),
#    and tokenized caches that don't exist yet.
# 2. Downloads the missing corpora here, on the login node.
# 3. Submits one CPU job per missing cache (slurm/tokenize.sh).
# 4. Submits the training job(s) to start once those have finished successfully.
#
# Safe to repeat: whatever is already downloaded, tokenized or trained is skipped, and an
# unfinished run resumes. If a tokenize job fails, the training jobs wait forever with reason
# DependencyNeverSatisfied: read logs/tokenize-<id>.out, then scancel them and run this again.
# Hugging Face datasets ("dataset_name" without "local:") are not downloaded here: slurm/setup.sh --download.

set -euo pipefail

DRY=0
if [[ "${1:-}" == "--dry-run" ]]; then DRY=1; shift; fi
TARGET="${1:?usage: bash slurm/submit.sh [--dry-run] <config folder or config.json>}"

cd "$(dirname "$0")/.."
source slurm/cluster_env.sh
mkdir -p logs

run() {
    if (( DRY )); then echo "[dry-run] $*"; else "$@"; fi
}

DOWNLOADS=()
TOKENIZE=()
while read -r kind item; do
    case "$kind" in
        download) DOWNLOADS+=("$item") ;;
        tokenize) TOKENIZE+=("$item") ;;
    esac
done < <(python -m moe.prepare "$TARGET")

if (( ${#DOWNLOADS[@]} )); then
    echo "Downloading: ${DOWNLOADS[*]}"
    # cluster_env.sh makes Hugging Face offline, which is right for jobs but not for this step.
    if (( DRY )); then
        echo "[dry-run] HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python -m moe.data ${DOWNLOADS[*]}"
    else
        HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python -m moe.data "${DOWNLOADS[@]}"
    fi
fi

TOKENIZE_JOBS=""
for config in ${TOKENIZE[@]+"${TOKENIZE[@]}"}; do
    if (( DRY )); then
        echo "[dry-run] sbatch --parsable slurm/tokenize.sh $config"
        job="DRYRUN"
    else
        job="$(sbatch --parsable slurm/tokenize.sh "$config")"
        job="${job%%;*}"            # --parsable may append ";<cluster>"
        echo "Tokenize job $job for $config"
    fi
    TOKENIZE_JOBS="$TOKENIZE_JOBS:$job"
done

AFTER=()
if [[ -n "$TOKENIZE_JOBS" ]]; then AFTER=(--dependency="afterok$TOKENIZE_JOBS"); fi

if [[ -d "$TARGET" ]]; then
    N=$(find "${TARGET%/}" -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')
    run sbatch ${AFTER[@]+"${AFTER[@]}"} --array=0-$((N - 1)) slurm/array.sh "$TARGET"
else
    run sbatch ${AFTER[@]+"${AFTER[@]}"} slurm/train.sh "$TARGET"
fi
