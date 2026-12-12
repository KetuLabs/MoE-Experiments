# MoE Experts — ECE1553 Project

Large language models usually run every parameter on every token. Mixture-of-Experts (MoE) layers take a different approach: each token routes itself to only a small subset of specialized feed-forward networks.

In this project, we start from [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M) (a small, 8-layer GPT-Neo model) and swap its dense MLPs for sparse top-k MoE layers. From there, we pursue two goals:

1. **Fairly compare architectures and training choices** — dense vs. MoE, uniform vs. varied expert counts per layer, top-k routing, auxiliary balancing losses, and backbone freezing.
2. **Look inside the trained experts** — see whether individual experts naturally specialize in particular parts of speech, tokens, or domains like Python, math, and Gujarati Wikipedia.

---

## How the Repo Works

The codebase supports two complementary workflows:

- **Controlled comparison runs (`run.py`)** are built for our benchmark tables and hyperparameter sweeps on Compute Canada. Every run is driven by a small JSON config, seeds everything deterministically, and evaluates on a fixed validation and test split.
- **Interactive notebooks (`*.ipynb`)** are built for hands-on exploration: inspecting the dense baseline, stepping through the MoE surgery, training per-domain experts with fast Triton/CUDA kernels, and visualizing what experts learn.

Because the notebook trainers pack tokens or batch data differently for speed, their training losses aren't directly comparable to `run.py`. Whenever we want to put a notebook checkpoint (or the original Hugging Face dense model) onto the exact same scoreboard, we evaluate it with `python -m moe.score`.

---

## Getting Started

The project targets **Python 3.11 or newer**. If you are running locally to explore notebooks or run tests, install the dependencies and optionally download the text corpora used by the domain notebooks:

```bash
pip install torch transformers datasets matplotlib pandas spacy python-dotenv ipykernel
python -m spacy download en_core_web_sm
python -m moe.data   # Downloads TinyStories plus Simple Wikipedia, Python, GSM8K, and Gujarati Wikipedia
```

If you are setting up on a **Compute Canada (Alliance) cluster** to launch Slurm jobs, follow the step-by-step cluster guide in [INSTRUCTIONS.md](INSTRUCTIONS.md).

---

## Running Comparison Experiments

Everything in the comparison pipeline starts with a JSON config that only needs to specify the fields you want to change from the defaults in `moe/config.py`.

```bash
# Step 1: Tokenize TinyStories once (each story ends with an EOS token)
python run.py --config configs/smoke.json --tokenize

# Step 2: Train and evaluate a configuration
python run.py --config configs/pretrained/moe_4x8_k2.json

# Step 3: Collect all finished runs into summary tables (runs.csv & runs_by_config.csv)
python -m moe.collect runs
```

Each run writes its outputs to `runs/<name>/`: the exact `config.json`, a `provenance.json` log (git commit, GPU, timestamps), epoch-by-epoch `metrics.csv`, checkpoints (`last.pt` and `best.pt`), and final `results.json`. When sweeping hyperparameters like auxiliary loss weights or freezing schedules, give each config a distinct `"name"` so runs don't collide.

### Dense vs. MoE: Knowledge and Reasoning Across Sizes

`configs/dense_vs_moe/` trains, from scratch at three model widths (`hidden_size` 64, 128, 256; 2 seeds each), three models that bracket an MoE:

- **dense small**: the MoE's compute per token (feed-forward width 4 × hidden);
- **MoE**: 8 experts per layer, 2 used per token (`expert_width` defaults to 2 × hidden);
- **dense large**: the MoE's total size (`mlp_width` = 16 × hidden = 8 experts × 2 × hidden).

Where the MoE lands between the two dense models says how much of its extra parameters it really uses. Besides the test loss, every `run.py` run now writes `probes.json` (`moe/probes.py`): accuracy on knowledge probes (simple facts) and reasoning probes (who did what, recalling a made-up name, cause and effect, negation, agreement across a gap, order of events), each a prompt with a right and a wrong ending, mirrored so a model that prefers one ending scores 50%. It also records the test loss by position in the story, to show how much each model gains from context. Score an older run with `python -m moe.probes runs/<name>`.

### Why the Comparisons Are Trustworthy

A lot of small details can silently invalidate an architecture comparison, so `run.py` enforces a few safeguards out of the box:

- **Same seed, same run.** A single `seed` fixes weight initialization, the training subset, and the per-epoch batch order—meaning a dense model and an MoE with the same seed see the exact same training data in the exact same order. Resuming a job after a Slurm timeout restores the scheduler and RNG states so it finishes identically to an uninterrupted run.
- **Fixed, token-weighted evaluation.** Validation and test splits are fixed once across all seeds, every story's `EOS` token is preserved and scored, and losses are computed in `float32` averaged per real token (never skewed by batch padding).
- **Clean separation of losses.** `train_loss`, `valid_loss`, and `test_loss` always report pure next-token cross-entropy. Load-balancing and router z-losses are computed only over real (non-padding) tokens and logged in their own columns, alongside router health metrics (`load_entropy` and `min_expert_share`) so collapsed experts can't hide behind a good loss.
- **Honest parameter accounting.** Since token and position embeddings make up ~86% of TinyStories-1M, `results.json` breaks out total, active-per-token, and non-embedding parameter counts.

### GPU Speedups

On CUDA, `run.py` enables `torch.compile` on the transformer body, `bf16` autocast (keeping the router, LayerNorms, and loss in `float32`), TF32, and fused AdamW automatically. If you want extra throughput for large sweeps on NVIDIA GPUs, configs can also opt into two Triton paths:

- `"fused_loss": true` computes the 50,257-way vocabulary cross-entropy without materializing the full logits matrix.
- `"triton_experts": true` replaces the per-expert Python loop with fused Triton router and expert kernels. **Currently disabled:** the expert kernel still implements the old Linear → GELU → LayerNorm → Linear expert, while `moe.model.Expert` is now Linear → GELU (tanh) → Linear, the same structure as GPT-Neo's dense MLP. Until the kernel is updated, a run with this option stops with an error; leave it off. The same applies to the notebook trainers' `"triton"` backend.

`fused_loss` matches the default PyTorch path up to `bf16` rounding; run the GPU test suite once on your cluster node before turning it on.

---

## Notebooks & Expert Analysis

### The results, as one story

Four notebooks hold the project's results. Read them in this order; each answers the question the one before it raises.

![The four notebooks](figures/notebook_story.svg)

1. **`MoEvsDense.ipynb`**: is a sparse model worth it? The MoE wins back about two-thirds of the gap to a dense model of its size.
2. **`DesignChoices.ipynb`**: which settings matter? More experts per token help; more experts per layer don't; balancing never hurts.
3. **`ExpertDynamics.ipynb`**: when does the routing form? Early: it collapses, partly recovers, then locks in.
4. **`AnalyzeExperts.ipynb`**: what does each expert learn? Early layers sort by word, late layers by context, and balancing sharpens both.

### Other notebooks

If you want to understand the model qualitatively or inspect what trained experts actually do:

- **`TinyStories.ipynb`** — Explores the original dense TinyStories-1M model before any surgery.
- **`BuildMoE.ipynb`** — Walks through replacing the dense MLPs with `Mixture` layers, verifying sparse vs. dense equivalence, and training either locally or with the two-stage CUDA Triton trainer.
- **`TrainDomains.ipynb`** — Trains frozen-backbone MoEs on individual corpora (Simple Wikipedia, Python, GSM8K, Gujarati Wikipedia) and on an equal mix of all five domains (`checkpoints/mixed_moe.pt`).
- **`experiments.ipynb`** — Runs `run.py`'s trainer interactively inside Jupyter.

To compare any notebook checkpoint or Hugging Face model directly against your `run.py` runs:

```bash
python -m moe.score --split both checkpoints/tinystories_moe.pt hf:roneneldan/TinyStories-1M
```

---

## Code Layout

```text
.
├── run.py                      # Main CLI entry point for config-driven experiments
├── setup.sh                    # Cluster environment setup and Hugging Face pre-download
├── cluster_env.sh              # Module/env loader sourced by Slurm jobs and Jupyter
├── INSTRUCTIONS.md             # Compute Canada & Slurm walkthrough
│
├── configs/                    # JSON run configs (smoke test, pretrained baselines)
├── slurm/                      # sbatch scripts (tokenize, single run, job arrays)
├── checkpoints/                # Pre-trained notebook & multi-domain MoE weights
│
├── moe/
│   ├── model.py                # Core Expert, Router, Mixture layers & checkpoint helpers
│   │
│   ├── config.py               # RunConfig dataclass (all comparison run defaults)
│   ├── dataset.py              # Tokenized TinyStories cache, PadCollator & seeded sampling
│   ├── models.py               # Model builder, load_run(), and text generation
│   ├── runner.py               # Training loop, FP32 token-weighted scoring, resume & provenance
│   ├── losses.py               # Padding-masked load-balancing, z-loss & router health metrics
│   ├── score.py                # CLI to score any checkpoint/HF model on the same split
│   ├── collect.py              # CLI to aggregate runs into CSVs with seed mean/std
│   │
│   ├── data.py                 # Corpus downloader for TinyStories & extra domains
│   ├── routing.py              # Token-level routing recorder & expert ablation utilities
│   ├── analyze.py              # Specialization tables, POS lift & domain plots
│   │
│   ├── train.py                # Simple PyTorch trainer used in notebooks
│   ├── fast_train.py           # Hybrid/Triton training wrapper for notebooks
│   ├── packed_train.py         # CUDA-graph & packed-block training loops
│   ├── compat.py               # Python 3.11 compatibility helpers
│   └── kernels/                # Custom Triton kernels (experts, attention, vocab loss)
│
└── tests/
    ├── test_runner.py          # Offline CPU tests (reproducibility, resume, padding, losses)
    ├── test_runner_cuda.py     # GPU parity checks for fused_loss, triton_experts & compile
    ├── test_packed_balance.py  # Load-balancing loss ignores padding in packed_train (CPU + GPU)
    └── test_kernels.py         # Unit tests for individual Triton kernels
```

---

## Running Tests

```bash
python -m unittest tests.test_runner tests.test_packed_balance # Fast, offline CPU checks
python -m unittest tests.test_runner_cuda tests.test_kernels tests.test_packed_balance # GPU parity checks (run on a CUDA node)
```
