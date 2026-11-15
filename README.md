# ECE1553Project: MoE Experts

Turns the dense feed-forward layers of [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M) (a small GPT-Neo) into sparse top-k Mixture-of-Experts layers, then looks at what each expert learns.

```bash
uv sync
uv run data.py   # TinyStories plus small samples of Wikipedia, Python, GSM8K and Gujarati Wikipedia
```

- `toy.ipynb`: swap the MLPs for experts, check them, and train them with a simple PyTorch loop (CPU, CUDA or MPS).
- `expert_specialization.ipynb`: what each expert in the trained `tinystories_moe.pt` specializes in.

| File | Contents |
|---|---|
| `moe.py` | Expert, router and Mixture layers; checkpoint save/load |
| `train.py` | The simple trainer and held-out loss |
| `data.py` | Reading and downloading the text corpora |
| `routing.py`, `analyze.py` | Recording routing decisions, and the tables and plots built from them |

Experiments and optimizations live on their own branches, e.g. `cuda-optimizations` for the Triton training kernels.
