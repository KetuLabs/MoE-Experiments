# ECE1553 Project: Mixture-of-Experts

We study how Mixture-of-Experts (MoE) models use expert computation, develop specialization, and trade capacity against efficiency. The task is next-token prediction, and the full plan is in [Proposal.pdf](Proposal.pdf).

## Status

| Step | Notebook | Status |
|---|---|---|
| Reproduce the baseline's eval loss | [experiment.ipynb](experiment.ipynb) | Done: 2.266, compared with 2.08 in the paper |
| Add a router and experts to the baseline | [moe_dissection.ipynb](moe_dissection.ipynb) | Done, with checks |
| Confirm the MoE can train | [moe_dissection.ipynb](moe_dissection.ipynb) | Done: overfits 32 stories |

## Setup

These steps assume conda and Python 3.11. Results were produced on an Apple GPU, and the notebooks fall back to CUDA or CPU.

```bash
conda create -n ece1553-moe python=3.11
```

```bash
conda activate ece1553-moe
```

```bash
pip install -r requirements.txt
```

No Hugging Face token is needed. The model and tokenizer download on first use, about 100 MB in total, and the dataset is in this repo. If you set a token, put it in `.env` or your environment. Never put one in a notebook.

## Reproduce the results

Run these from the repo root. Each command re-runs a notebook and overwrites its saved outputs.

**1. Eval loss, about 11 minutes on an Apple GPU, and about 5 GB of GPU memory:**

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 experiment.ipynb
```

```bash
python plot_results.py
```

**2. MoE walkthrough and overfit test, about 5 minutes on an Apple GPU:**

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 moe_dissection.ipynb
```

You can also open either notebook and run all cells in order.

## Expected results

**Eval loss** for `roneneldan/TinyStories-1M` on all 21,990 validation stories:

| Method | Loss | Paper | Difference |
|---|---|---|---|
| **Per story (main result)** | 2.266 | 2.08 | +0.186 |
| **Fixed blocks** | 2.418 | 2.08 | +0.338 |

Expect differences only from about the fifth decimal place between devices. The gap to the paper is unexplained, and `experiment.ipynb` lists what was checked.

**MoE overfit test** on 32 stories with 4 experts per layer and 2 active:

| | Start | After 150 epochs |
|---|---|---|
| **Loss** | About 10.83 | About 0.06 |
| **Next-token accuracy** | 0% | About 99% |

Exact values can vary between devices and library versions. This only shows that the model can train, not how well it performs.

![Eval loss compared with the paper](loss_comparison.png)

## Repo layout

| Path | What it is |
|---|---|
| `experiment.ipynb` | Baseline eval loss, compared with the paper |
| `moe_dissection.ipynb` | Model walkthrough, MoE modules and overfit test |
| `plot_results.py` | Makes `loss_comparison.png` from the results file |
| `eval_loss_results.json` | Results from the full eval run |
| `data/` | Validation stories, with source and licence details |
| `requirements.txt` | Package versions used |
| `Proposal.pdf` | Project proposal |

The 1.92 GB training file isn't in this repo; see [data/README.md](data/README.md).

## Key design choices

- **What changes:** only each layer's FCN is replaced. Attention, layer norms and embeddings stay the same.
- **Comparing models:** use the per-story loss for every model, and train from fresh weights.
- **Parameter counts:** token embeddings are 86% of the baseline's parameters, because it keeps a 50,257-token vocabulary. Keep this in mind when building equal-parameter baselines.

## References

- Eldan & Li, 2023. [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)
- Dataset: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- Model: [roneneldan/TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M)
