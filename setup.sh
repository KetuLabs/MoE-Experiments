#!/bin/bash
# One-time setup of the project's Python environment on an Alliance (Compute Canada) cluster.
#
# Run from the repo folder, in a plain SSH login shell (NOT the JupyterHub terminal):
#
#   bash setup_cluster.sh              # create the env (or update packages in an existing one)
#   bash setup_cluster.sh --recreate   # delete the env and build it again from scratch
#   bash setup_cluster.sh --download   # also pre-download the model, tokenizer and dataset
#
# Afterwards: `source cluster_env.sh` in shells and job scripts, and pick the
# "Python (moe)" kernel in JupyterLab (restart the JupyterHub server first).

set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${MOE_ENV_DIR:-$HOME/envs/moe}"
KERNEL_NAME="moe"
MODEL_NAME="roneneldan/TinyStories-1M"
TOKENIZER_NAME="EleutherAI/gpt-neo-125M"
DATASET_NAME="roneneldan/TinyStories"

RECREATE=0
DOWNLOAD=0
for arg in "$@"; do
    case "$arg" in
        --recreate) RECREATE=1 ;;
        --download) DOWNLOAD=1 ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

step() { echo; echo "==> $*"; }
fail() { echo; echo "ERROR: $*" >&2; exit 1; }

# --- 0. Refuse to run inside JupyterHub ---------------------------------------
# pip run from the JupyterHub terminal installed packages outside the env.
if [[ -n "${JUPYTERHUB_USER:-}" || "${PYTHONPATH:-}" == *jupyterhub* ]]; then
    fail "This looks like a JupyterHub terminal. Run this script from a plain SSH login shell."
fi

# --- 1. Clean module state -----------------------------------------------------
step "Loading modules (StdEnv/2023, python/3.11, arrow)"
if ! type module >/dev/null 2>&1; then
    source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
fi
module purge
module load StdEnv/2023 python/3.11 arrow

# --- 2. Virtual environment ----------------------------------------------------
if [[ $RECREATE -eq 1 && -d "$ENV_DIR" ]]; then
    step "Removing existing env at $ENV_DIR"
    rm -rf "$ENV_DIR"
fi
if [[ ! -d "$ENV_DIR" ]]; then
    step "Creating virtualenv at $ENV_DIR"
    mkdir -p "$(dirname "$ENV_DIR")"
    virtualenv --no-download "$ENV_DIR"
fi
PY="$ENV_DIR/bin/python"
[[ -x "$PY" ]] || fail "$PY does not exist. Try: bash setup_cluster.sh --recreate"

# The env must have its own pip; otherwise pip from a module installs elsewhere.
"$PY" -c "import pip, os, sys; assert os.path.realpath(pip.__file__).startswith(os.path.realpath(sys.prefix))" \
    || fail "The env has no pip of its own. Run: bash setup_cluster.sh --recreate"

# --- 3. Packages ---------------------------------------------------------------
step "Installing packages from the cluster wheelhouse"
# Always call the env's own python, so packages can't land anywhere else.
# (No `pip install --upgrade pip`: that step removed pip from the env last time.)
"$PY" -m pip install --no-index -r "$REPO_DIR/requirements-cluster.txt" ipykernel

# --- 4. Jupyter kernel ---------------------------------------------------------
step "Registering Jupyter kernel 'Python ($KERNEL_NAME)'"
LAUNCHER="$ENV_DIR/bin/kernel.sh"
cat > "$LAUNCHER" <<EOF
#!/bin/bash
# Jupyter kernel launcher: load the modules (arrow!), then start the env's python.
source "$REPO_DIR/cluster_env.sh"
exec "$PY" "\$@"
EOF
chmod +x "$LAUNCHER"

"$PY" -m ipykernel install --user --name "$KERNEL_NAME" --display-name "Python ($KERNEL_NAME)"
"$PY" - "$LAUNCHER" "$KERNEL_NAME" <<'EOF'
import json, os, sys
launcher, name = sys.argv[1], sys.argv[2]
path = os.path.expanduser(f"~/.local/share/jupyter/kernels/{name}/kernel.json")
spec = json.load(open(path))
spec["argv"][0] = launcher
json.dump(spec, open(path, "w"), indent=1)
print("kernel argv:", spec["argv"])
EOF

# --- 5. Check ------------------------------------------------------------------
step "Checking imports through the kernel launcher"
"$LAUNCHER" -c "import torch, transformers, datasets, pyarrow, dotenv; \
print('ok  torch', torch.__version__, '| transformers', transformers.__version__, \
'| datasets', datasets.__version__, '| pyarrow', pyarrow.__version__)"

# --- 6. Optional: pre-download (login node only; compute nodes have no internet) -
if [[ $DOWNLOAD -eq 1 ]]; then
    export HF_HOME="${HF_HOME:-$SCRATCH/hf}"
    step "Downloading model, tokenizer and dataset into $HF_HOME"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" - "$MODEL_NAME" "$TOKENIZER_NAME" "$DATASET_NAME" <<'EOF'
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
model_name, tokenizer_name, dataset_name = sys.argv[1:]
AutoTokenizer.from_pretrained(tokenizer_name)
AutoModelForCausalLM.from_pretrained(model_name)
ds = load_dataset(dataset_name)
print("downloaded:", {split: len(d) for split, d in ds.items()})
EOF
fi

step "Done"
echo "  Shells and job scripts:  source $REPO_DIR/cluster_env.sh"
echo "  JupyterLab:              stop/start your server, then pick 'Python ($KERNEL_NAME)'"

