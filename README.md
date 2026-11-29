# ECE1553Project: MoE Experts

Turns the dense feed-forward layers of [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M) (a small GPT-Neo) into sparse top-k Mixture-of-Experts layers, compares architectures and hyperparameters, and looks at what each expert learns.

## Two ways to train

| | Use it for | Entry point |
|---|---|---|
| **Comparison runs** | Every number that goes into a comparison: dense vs. MoE, expert counts, top-k, learning rates, load-balancing weights | `run.py` + a JSON config, on the cluster with Slurm ([INSTRUCTIONS.md](INSTRUCTIONS.md)) |
| **Notebooks** | Exploring, the per-domain experts, the Triton packed training path | `BuildMoE.ipynb`, `TrainDomains.ipynb`, `AnalyzeExperts.ipynb` |

The notebook trainers (`moe/train.py`, `moe/fast_train.py`) pack or batch data differently and score a different validation set, so their losses are **not** comparable with `run.py`'s. Score any notebook checkpoint with `python -m moe.score` to put it on the same scale.

## Setup

Python 3.11 or newer, everywhere (the cluster setup loads 3.11).

```bash
pip install torch transformers datasets matplotlib pandas spacy python-dotenv ipykernel
python -m spacy download en_core_web_sm
python -m moe.data   # TinyStories plus small samples of Wikipedia, Python, GSM8K and Gujarati Wikipedia
```

## Comparison runs

```bash
python run.py --config configs/smoke.json --tokenize   # once: tokenize TinyStories (every story ends with EOS)
python run.py --config configs/pretrained/moe_4x8_k2.json
python -m moe.collect runs                             # every finished run -> runs.csv and runs_by_config.csv
```

A config lists only the settings that differ from the defaults in `moe/config.py`. For two-stage training (routers and experts first with the backbone frozen, then everything at a lower rate), set `freeze_backbone_epochs` and `unfrozen_lr`; `configs/pretrained/moe_4x8_k2_staged.json` is a starting point (rates taken from `fit_hybrid`, not yet tuned for this trainer). Each run folder holds `config.json`, `provenance.json` (git commit, GPU, start and resume times), `metrics.csv` (one row per epoch) and `results.json`.

What makes two runs comparable:

- **Same seed, same run.** The seed sets the model's random weights, the training subset and the order of batches, and nothing else does. A dense model and an MoE with the same seed see the same batches. Resuming after a timeout gives the same result as an uninterrupted run. (On CUDA, bf16 and atomic adds make repeats agree to about 1e-3, not bit for bit.)
- **Same yardstick.** Validation and test losses are averaged over every scored token (each story's EOS included, padding excluded), in float32, on a validation and test split fixed for all runs.
- **Plain loss.** `train_loss`, `valid_loss` and `test_loss` are next-token loss only. The load-balancing and z-losses are logged in their own columns, so runs with different `load_balance_alpha` compare directly.
- **Router health.** `load_entropy` (1 = experts used evenly) and `min_expert_share` (0 = an expert is never used) show collapse that the loss alone hides.
- **Parameter counts.** `results.json` gives total, active-per-token, and both without embeddings. Embeddings are 86% of TinyStories-1M, so compare architectures on the non-embedding counts.
- **No silent mixing.** Resuming a run folder with changed settings stops with an error. A cache tokenized differently from the config is refused.

Rules for the comparison tables: train every architecture on the same data and seeds, give each the same tuning budget, tune on `best_valid_loss`, and report `test_loss` once, as the mean ± standard deviation over 3 seeds next to a dense baseline trained the same way.

### CUDA speedups

On by default: `torch.compile` of the transformer, bf16 autocast (the router stays in float32), TF32, fused AdamW, pinned-memory loading with persistent workers, and no GPU-to-CPU sync per step. Two more are switched on per config, because they replace computation with Triton kernels:

- `"fused_loss": true`: the vocabulary loss without materializing the 50,257-wide logits. This saves the most memory and time on this model.
- `"triton_experts": true`: the Triton router and expert kernels instead of the per-expert loop.

Both compute what the default path computes, up to bf16 rounding. Check that on the cluster's GPU with `python -m unittest tests.test_runner_cuda` before turning them on. Each run records which path trained it.

## Notebooks

- `BuildMoE.ipynb`: swap the MLPs for experts, check them, and train them with a simple PyTorch loop (CPU, CUDA or MPS), or with the fast hybrid Triton path on CUDA.
- `TrainDomains.ipynb`: one MoE per extra domain (Simple Wikipedia, Python, GSM8K, Gujarati Wikipedia) on the frozen TinyStories-1M backbone, plus one trained on all five corpora in equal amounts (`checkpoints/mixed_moe.pt`). The packed blocks it trains on let tokens attend across document boundaries.
- `AnalyzeExperts.ipynb`: what each expert specializes in. Set `CORPUS` to analyze any checkpoint; `moe.models.load_run(run_dir)` loads a `run.py` run.
- `experiments.ipynb`: `run.py`'s trainer, interactively.
- `TinyStories.ipynb`: a first look inside the original dense model.

## Code

```
run.py               Train one config (what the Slurm jobs run)
configs/  slurm/     Run configs and Slurm job scripts
moe/
  config.py          RunConfig: every setting of a comparison run
  dataset.py         Tokenized TinyStories, padding, seeded shuffling
  models.py          build_model, load_run, generate
  runner.py          Training loop, scoring, checkpoints, provenance
  losses.py          Load-balancing and z-loss over real tokens; expert-usage statistics
  score.py           python -m moe.score: any model on run.py's validation/test stories
  collect.py         python -m moe.collect: all runs into one table
  model.py           Expert, router and Mixture layers; parameter counts; checkpoint save/load
  train.py           The notebooks' simple trainer and held-out loss
  fast_train.py      fit / fit_hybrid: the Triton training paths
  packed_train.py    CUDA-graph training loops and the packed token cache
  kernels/           Triton kernels: experts.py, attention.py, loss.py, frozen_loss.py
  data.py            Reading and downloading the text corpora
  routing.py         Recording which experts each token is routed to
  analyze.py         Tables and plots built from the routing records
tests/               test_runner.py (CPU), test_runner_cuda.py and test_kernels.py (GPU)
checkpoints/         Trained notebook weights
data/                Downloaded text (not committed)
```

Run the tests with `python -m unittest tests.test_runner` (CPU, offline), and on a GPU node `python -m unittest tests.test_runner_cuda tests.test_kernels`.
