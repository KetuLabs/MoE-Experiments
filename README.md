# ECE1553 Project: Mixture-of-Experts

We study how Mixture-of-Experts (MoE) models use expert computation, develop specialization, and trade capacity against efficiency. The task is next-token prediction.

## Train on Apple Silicon with MLX

Open [toy_mlx.ipynb](toy_mlx.ipynb) with the environment from `uv sync --extra mlx`. Its first settings cell controls the filename in `data/`, MoE architecture, and training hyperparameters. The notebook includes the measured fast configuration with dense-teacher initialization, queued updates, staged loss sampling, and a flat-then-cosine schedule. It accepts UTF-8 text, JSONL, and CSV.

The terminal entry point uses the same kernels with the original full-loss training schedule by default. Run a short test with:

```sh
uv run --extra mlx python train_mlx.py --steps 300 --eval-every 100
```

For a full pass with the local TinyStories training file, run:

```sh
uv run --extra mlx python train_mlx.py --train-file data/TinyStories-train.txt.nosync.txt --epochs 1
```

Without a training file, the script uses a 95/5 split of the TinyStories validation text. The first pass packs the text into reusable 16-bit token files under `.mlx-cache/`. By default, validation uses up to 50 batches about ten times per epoch.

Use `--from-pytorch moe_stage1.pt` to import the notebook's trained weights, or `--from-mlx moe_stage1_mlx.safetensors` to warm-start from a native checkpoint with a new optimizer. PyTorch is used for the initial Hugging Face or `.pt` weight import. MLX runs the full training step and loads native checkpoints directly. The default uses a BF16 vocabulary projection and FP32 loss accumulation. Pass `--fp32-head` to use FP32 for the projection as well.

For a full-precision comparison with PyTorch, also set `MLX_ENABLE_TF32=0` before starting Python.

For a fresh model, training starts with dense-teacher calibration: each layer's experts regress onto the pretrained dense MLP output for the same input, with no vocabulary projection and no gradient across layers. The expert weight matrices then train with Muon, and the other trainable parameters with AdamW. Calibration uses a load-balancing weight of 1.0, because at 0.01 half the experts in most layers went unused. On the 1,600-update benchmark this lowered final held-out loss from 3.54 to 2.31. Use `--calibration-steps` (default 3,200; 0 skips), `--optimizer adamw`, and `--observed-vocab` (softmax over tokens seen in training) to change this.

Training uses custom Metal attention for four-channel FP32 heads at sequence lengths from 128 to 512. The kernels handle causal and sliding-window attention and compute gradients for the query, key, and value inputs. Pass `--no-metal-attention` in the terminal to use stock MLX attention. Other shapes use stock MLX automatically.

The default trainer also uses custom dispatch for four FP32 experts with top-2 routing, 64-wide activations, and 1,024–8,192 tokens per batch, plus fused bias, GELU, and LayerNorm for supported expert rows. On M5 GPUs with macOS 27 or newer, the BF16 vocabulary loss uses Metal TensorOps to process 2,048–8,192 target tokens in tiles. It computes the full softmax and the hidden-state gradient without storing the full logits matrix. Pass `--no-metal-routing` or `--no-metal-loss` in the terminal to compare with stock MLX.

Run the kernel output and gradient checks on an Apple GPU:

```sh
uv run --extra mlx python -m unittest test_metal_attention test_metal_training_kernels
```

## Repo layout

| Path | What it is |
|---|---|
| `toy_mlx.ipynb` | Interactive MLX training, checkpointing and generation |
| `moe_mlx.py`, `train_mlx.py` | Native model and command-line trainer |
| `metal_attention.py` | Custom Metal attention forward and backward |
| `metal_routing.py`, `metal_vocab_loss.py` | Custom expert dispatch and tiled vocabulary loss |
| `metal_expert_activation.py` | Fused expert bias, GELU, and LayerNorm |
| `data/` | Training and validation stories, with source and licence details |
| `pyproject.toml`, `uv.lock` | Python dependencies and lockfile |

Download the original training and validation text from the TinyStories dataset linked below and place the files in `data/`. Set `DATASET_FILE` to the training filename in the notebook.

## Key design choices

- **What changes:** only each layer's FCN is replaced. Attention, layer norms and embeddings stay the same.
- **Comparing models:** use the per-story loss for every model, and train from fresh weights.
- **Parameter counts:** token embeddings are 86% of the baseline's parameters, because it keeps a 50,257-token vocabulary. Keep this in mind when building equal-parameter baselines.

## References

- Eldan & Li, 2023. [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)
- Dataset: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- Model: [roneneldan/TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M)
