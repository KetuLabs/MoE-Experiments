# MoE Experts (ECE1553 Project)

Replacing dense feed-forward networks (FFNs) in compact GPT-Neo language models (`TinyStories-1M`, `h = 64`, 8 layers) with sparse top-k Mixture-of-Experts (MoE) layers.

This repository supports:
1. **Controlled comparison runs (`run.py` + `configs/`)** on Compute Canada (Alliance) clusters via SLURM: expert partitioning ($E$), top-$k$ routing sparsity, auxiliary load-balancing ($\alpha_{\mathrm{lb}}$), layer-wise expert placement, width/capacity scaling ($h = 64, 128, 256$), and multi-domain evaluation.
2. **Analysis notebooks (`notebooks/*.ipynb`)** for summarizing run results, routing dynamics, inference speed, and token/layer-level expert specialization.

---

## Codebase Overview

```text
.
├── run.py                    # Main CLI for config-driven training & evaluation
├── requirements.txt          # Local Python dependencies (running models & notebooks)
├── pyproject.toml            # Package & uv project configuration
│
├── configs/                  # JSON experiment configs grouped by study
│   ├── dense_pt/             # Fine-tuned pretrained dense baselines
│   ├── k_selection_evenness/ # Top-k sweep across E = 4, 8, 16
│   ├── more_experts{,_lb}/   # Expert count E = 2..32 (alpha = 0 and 0.01)
│   ├── load_balancing{,_e04}/# Auxiliary load-balance alpha sweep (0..1)
│   ├── varying_experts{,_lb,_a0.1}/ # Layer placement layouts (alpha = 0, 0.01, 0.1)
│   ├── moe_vs_dense{,_lb}/   # From-scratch width scaling (h = 64, 128, 256)
│   ├── capacity_scality/     # Active-compute-matched FFN & middle-layer capacity scaling
│   ├── multi_domain*/        # Single-domain & 5-corpus mixed experiments + alpha sweep
│   └── pretrained_controls/, expert_output_scale/
│
├── slurm/                    # Alliance cluster setup & SLURM submission scripts
│   ├── setup.sh              # One-time cluster virtualenv + HF cache setup
│   ├── cluster_env.sh        # Module & offline environment loader for shells and SLURM
│   ├── requirements-cluster.txt  # Cluster dependencies (installed via --no-index)
│   ├── tokenize.sh           # One-time CPU dataset tokenization
│   ├── train.sh              # Single-config GPU job
│   ├── array.sh              # Parallel job array over a config directory
│   └── submit.sh             # Auto download + tokenize + submit dependency chain
│
├── moe/                      # Core package
│   ├── config.py             # RunConfig dataclass & naming/defaults
│   ├── model.py              # Expert, Router, Mixture layers & MLP surgery
│   ├── models.py             # Model builders, load_run(), text generation
│   ├── dataset.py            # Tokenized splits, PadCollator, seeded sampling
│   ├── runner.py             # Training loop, checkpointing, FP32 loss, resume & probes
│   ├── losses.py             # Auxiliary load-balancing & router z-loss + health metrics
│   ├── probes.py             # Knowledge/reasoning probes & position loss
│   ├── prepare.py            # Dependency planner for slurm/submit.sh
│   ├── data.py               # Corpus downloader (TinyStories & extra domains)
│   ├── collect.py            # Aggregate finished runs into runs/runs.csv & runs/runs_by_config.csv
│   ├── score.py              # Evaluate checkpoints/HF models on the same split
│   ├── routing.py            # Token-level routing trace & knockout ablations
│   ├── results.py, analyze.py, dynamics.py, speed.py  # Notebook analysis helpers
│   ├── train.py, fast_train.py, packed_train.py       # Notebook trainers
│   └── kernels/              # Optional CUDA/Triton kernels (kept for 10 GB slice speedups)
│
├── notebooks/                # Demo & analysis notebooks (numbered reading order)
│   ├── 00.BestModelDemo.ipynb    # Interactive showcase of the best h = 64, alpha = 0.1 MoE
│   ├── 01.MoEvsDense.ipynb       # Analysis 1: MoE vs. size- and compute-matched dense
│   ├── 02.DesignChoices.ipynb    # Analysis 2: top-k, expert count, balancing, placement
│   ├── 03.ExpertDynamics.ipynb   # Analysis 3: routing lifecycle, collapse, dead experts
│   ├── 04.AnalyzeExperts.ipynb   # Analysis 4: token/POS specialization & knockouts
│   └── 05.InferenceSpeed.ipynb   # Analysis 5: inference throughput & latency breakdown
│
├── checkpoints/              # Saved notebook checkpoints (*.pt)
├── runs/                     # Completed experiment outputs & summary CSVs (runs/runs.csv)
├── figures/, inference/      # Exported architecture diagrams and timing CSVs
└── tests/                    # Unit & CUDA parity tests
```

---

## Local Setup, Demos & Tests

Target **Python 3.11+**. Two separate dependency files are maintained so local and SLURM cluster setups stay independent:
- **`requirements.txt`**: minimal dependencies to run models, demos, evaluation, and analysis notebooks locally (`pip install -r requirements.txt`).
- **`slurm/requirements-cluster.txt`**: Alliance/SLURM offline wheelhouse dependencies used by `slurm/setup.sh` (`triton` included; `pyarrow` comes from `module load arrow`).

### 1. Install local dependencies

```bash
git clone https://github.com/KetuLabs/MoE-Experiments.git
cd MoE-Experiments
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install ipykernel jupyterlab               # needed if running notebooks locally
```

*(Or, if you use `uv` on Python 3.14+: `uv sync` from `pyproject.toml` / `uv.lock`.)*

Optional extras depending on what you run:
- `pip install spacy && python -m spacy download en_core_web_sm` (needed only for `notebooks/04.AnalyzeExperts.ipynb` and optional word-type plots in `notebooks/00.BestModelDemo.ipynb`)
- `python -m moe.data TinyStories-train TinyStories-valid` (needed for the `notebooks/02.DesignChoices.ipynb` output-scale cell and `notebooks/04.AnalyzeExperts.ipynb`; run `python -m moe.data` with no args to fetch all 5 corpora)

### 2. Run the demo & analysis notebooks

Launch Jupyter from the repo root (each notebook automatically switches to the repo root):

```bash
jupyter lab
```

- **Demo:** [`notebooks/00.BestModelDemo.ipynb`](notebooks/00.BestModelDemo.ipynb) — quick showcase of our best `h = 64, alpha = 0.1` MoE (`[4, 4, 4, 8, 8, 4, 4, 4]`): story generation, layerwise expert activation stats, and token specialization.
- **Analysis sequence (1 → 5):**
  1. [`notebooks/01.MoEvsDense.ipynb`](notebooks/01.MoEvsDense.ipynb) — MoE vs. size-matched and compute-matched dense models.
  2. [`notebooks/02.DesignChoices.ipynb`](notebooks/02.DesignChoices.ipynb) — experts per token, expert count, load balancing, and layer placement.
  3. [`notebooks/03.ExpertDynamics.ipynb`](notebooks/03.ExpertDynamics.ipynb) — routing lifecycle, collapse, recovery, and dead experts during training.
  4. [`notebooks/04.AnalyzeExperts.ipynb`](notebooks/04.AnalyzeExperts.ipynb) — token/word-type specialization, cross-domain shifts, and knockout ablations.
  5. [`notebooks/05.InferenceSpeed.ipynb`](notebooks/05.InferenceSpeed.ipynb) — scoring and generation throughput plus per-component latency breakdown.

**Quick CLI demo (local training & scoring):**

```bash
python run.py --config configs/dense_pt/dense_s0.json      # train/eval a config on CPU, MPS, or CUDA
python -m moe.score checkpoints/tinystories_moe.pt         # score a saved demo checkpoint
python -m moe.score hf:roneneldan/TinyStories-1M           # score the dense HF baseline
python -m moe.collect runs                                 # rebuild runs/runs.csv & runs/runs_by_config.csv
```

Each `run.py` experiment writes `config.json`, `provenance.json`, `metrics.csv`, `steps.csv`, `probes.json`, and `results.json` to `runs/<run_name>/`.

### 3. Run tests

Offline CPU tests:

```bash
python -m unittest tests.test_runner tests.test_prepare tests.test_probes
```

CUDA parity & kernel tests on a GPU node:

```bash
python -m unittest tests.test_runner_cuda tests.test_kernels tests.test_packed_balance
```

---

## Alliance (Compute Canada) & SLURM Setup

Compute nodes on Alliance clusters (Fir, Nibi, Rorqual, Narval) have **no internet access**. Download models/data on a login node, store large caches in `$SCRATCH`, and submit training via `sbatch`.

- `~` (`$HOME`): small quota (code and virtualenv go here; delete old `checkpoints/last.pt` from finished runs if disk space gets tight).
- `$SCRATCH`: large and fast (Hugging Face cache `$SCRATCH/hf` and tokenized datasets go here).

### 1. Clone and set your SLURM account

Run from a plain SSH login shell (not the JupyterHub terminal):

```bash
git clone https://github.com/KetuLabs/MoE-Experiments.git ~/ece1553-moe
cd ~/ece1553-moe
sshare -U   # find your allocation account (e.g. def-<pi>)
```

Save your SLURM account in `~/.bashrc`:

```bash
echo 'export SBATCH_ACCOUNT=def-<pi>' >> ~/.bashrc
echo 'export SALLOC_ACCOUNT=def-<pi>' >> ~/.bashrc
source ~/.bashrc
```

### 2. Create the cluster environment & download TinyStories

```bash
cd ~/ece1553-moe
bash slurm/setup.sh --download
```

This loads `StdEnv/2023 python/3.11 arrow`, creates `~/envs/moe`, installs `slurm/requirements-cluster.txt` offline from the cluster wheelhouse, registers the **Python (moe)** Jupyter kernel, and caches `roneneldan/TinyStories-1M`, `EleutherAI/gpt-neo-125M`, and `roneneldan/TinyStories` into `$SCRATCH/hf`.

Verify the cache:

```bash
ls $SCRATCH/hf/hub
```

If the environment ever breaks, rebuild it with `bash slurm/setup.sh --recreate --download`. In interactive shells or custom scripts, load the environment with `source slurm/cluster_env.sh`.

### 3. Tokenize TinyStories (one time per cluster)

```bash
mkdir -p logs
sbatch slurm/tokenize.sh
```

Wait for tokenization to finish (`squeue -u $USER`) before submitting TinyStories training jobs; it builds `$SCRATCH/tinystories_tok256_eos`.

*(For `local:<corpus>` or `local:mixed` configs, run `bash slurm/submit.sh <config_or_dir>` from the login node instead: it downloads missing corpora to `data/`, submits CPU tokenize jobs, and queues training with `afterok` dependencies. Use `--dry-run` to preview.)*

### 4. Submit SLURM training jobs

**Single config:**

```bash
sbatch slurm/train.sh configs/dense_pt/dense_s0.json
```

**Job array (one GPU task per non-symlink config in a folder):**

```bash
N=$(find configs/varying_experts_a0.1 -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')
sbatch --array=0-$((N - 1)) slurm/array.sh configs/varying_experts_a0.1
```

Override `#SBATCH` defaults on the command line as needed:
- **GPU slice size:** `slurm/array.sh` defaults to `h100_1g.10gb:1` (fits `h = 64` configs cleanly when `"fused_loss": true` is enabled). For `h = 128` or `h = 256` configs, pass a larger slice such as `--gpus=nvidia_h100_80gb_hbm3_3g.40gb:1` (`sinfo -o "%G" | sort -u` lists cluster GPU names).
- **Walltime:** pass e.g. `--time=0-02:00` for shorter queue waits; give enough time for at least 1 epoch (`checkpoints/last.pt` saves after every epoch).

### 5. Monitor, resume, and collect results

| Task | Command |
|---|---|
| Check queued / running jobs | `squeue -u $USER` (`PD` = pending, `R` = running) |
| Inspect live job log | `tail -f logs/<jobname>-<jobid>.out` |
| Check completed / failed array tasks | `sacct -j <jobid> -X -n -o JobID%18,State%12,ExitCode,Elapsed` |
| Cancel a job or array tasks | `scancel <jobid>` (or `scancel '<jobid>_[8-15]'`) |
| Collect finished runs into CSV tables | `source slurm/cluster_env.sh && python -m moe.collect runs` |

If a job hits `TIMEOUT`, resubmit the exact same `sbatch` command: `run.py` automatically resumes from `checkpoints/last.pt`. Finished runs with `results.json` are skipped cleanly.

*(Optional JupyterHub workflow: after running `slurm/setup.sh`, restart your JupyterHub server and select the **Python (moe)** kernel.)*

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `LocalEntryNotFoundError` / Hugging Face offline error | On login node: `bash slurm/setup.sh --download` |
| `No tokenized data at ...` | Run `sbatch slurm/tokenize.sh` (or `bash slurm/submit.sh ...` for local corpora) |
| `Disk quota exceeded` in `$HOME` | Delete `checkpoints/last.pt` from completed runs (`for d in runs/*/; do [ -f "${d}results.json" ] && rm -f "${d}checkpoints/last.pt"; done`) |
| `CUDA out of memory` on `1g.10gb` | Set `"fused_loss": true` for `h = 64` configs, or request `--gpus=nvidia_h100_80gb_hbm3_3g.40gb:1` |
| Job fails immediately with no log | Run `mkdir -p logs` and resubmit |
| `No module named 'pyarrow'` in Jupyter | Re-run `bash slurm/setup.sh`, restart JupyterHub server, pick **Python (moe)** |
