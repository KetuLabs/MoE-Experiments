# ECE1553Project: MoE Experts

Turns the dense feed-forward layers of [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M) (a small GPT-Neo) into sparse top-k Mixture-of-Experts layers, then looks at what each expert learns.

## Setup

Python 3.12 or newer.

```bash
pip install torch transformers datasets matplotlib pandas spacy python-dotenv ipykernel
python -m spacy download en_core_web_sm
python -m moe.data   # TinyStories plus small samples of Wikipedia, Python, GSM8K and Gujarati Wikipedia
```

## Notebooks

- `build_moe.ipynb`: swap the MLPs for experts, check them, and train them with a simple PyTorch loop (CPU, CUDA or MPS).
- `analyze_experts.ipynb`: what each expert in the trained `checkpoints/tinystories_moe.pt` specializes in.
- `TinyStories.ipynb`: a first look inside the original dense model.

## Code

```
moe/
  model.py     Expert, router and Mixture layers; checkpoint save/load
  train.py     The simple trainer and held-out loss
  data.py      Reading and downloading the text corpora
  routing.py   Recording which experts each token is routed to
  analyze.py   Tables and plots built from the routing records
checkpoints/   Trained weights
data/          Downloaded text (not committed)
```

## This branch: cuda-optimizations

Fast training on CUDA GPUs with Triton kernels, on top of main.

```
moe/fast_train.py    fit / fit_hybrid: the Triton training paths (python -m moe.fast_train)
moe/packed_train.py  CUDA-graph training loops and the packed token cache
moe/kernels/         experts.py, attention.py, loss.py, frozen_loss.py
tests/test_kernels.py
```

`BuildMoE.ipynb` gains a **Fast hybrid training** section.

## Experiment: multi-domain

`TrainDomains.ipynb` trains one MoE per extra domain (Simple Wikipedia, Python, GSM8K, Gujarati Wikipedia): fresh experts on the dense TinyStories-1M backbone, which stays frozen. Checkpoints go to `checkpoints/<domain>_moe.pt`. The first 1,000 documents of each domain are held out for validation and analysis. Its last section trains one more MoE on all five corpora at once, in equal amounts (`checkpoints/mixed_moe.pt`). Set `CORPUS` in `AnalyzeExperts.ipynb` to analyze any of them. Needs an NVIDIA GPU; Triton ships with the Linux PyTorch wheels. Run the kernel tests with `python -m unittest tests.test_kernels`.
