"""Native MLX implementation of the TinyStories GPT-Neo top-k MoE in toy.ipynb."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from metal_attention import causal_attention
from metal_expert_activation import fused_activation
from metal_layer_norm import LayerNorm
from metal_routing import combine, dispatch_features, route_top2
from metal_vocab_loss import supports_tiled_loss, tiled_cross_entropy

MODEL_ID = "roneneldan/TinyStories-1M"
TOKENIZER_ID = "EleutherAI/gpt-neo-125M"


class Attention(nn.Module):
    def __init__(self, config, window, metal_attention):
        super().__init__()
        width = config["hidden_size"]
        self.heads = config["num_heads"]
        self.window = window
        self.metal_attention = metal_attention
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width)

    def __call__(self, x, local_mask):
        batch, length, width = x.shape
        head_dim = width // self.heads
        shape = (batch, length, self.heads, head_dim)
        if self.metal_attention and head_dim == 4 and x.dtype == mx.float32 and 128 <= length <= 512:
            # One packed projection; the Metal kernels read its
            # (batch, time, 3, heads, 4) layout directly.
            weight = mx.concatenate([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight])
            qkv = (x @ weight.T).reshape(batch, length, 3, self.heads, head_dim)
            y = causal_attention(qkv, min(length, self.window or length))
            return self.out_proj(y.reshape(x.shape))
        q, k, v = (proj(x).reshape(shape).transpose(0, 2, 1, 3)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        mask = local_mask if self.window and length > self.window else "causal"
        # GPT-Neo uses unscaled dot products. Preserve the scale when
        # padding narrow heads for the stock MLX implementation.
        if head_dim < 32:
            padding = [(0, 0)] * 3 + [(0, 32 - head_dim)]
            q, k, v = (mx.pad(tensor, padding) for tensor in (q, k, v))
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
        y = y[..., :head_dim].transpose(0, 2, 1, 3).reshape(x.shape)
        return self.out_proj(y)


class Experts(nn.Module):
    def __init__(self, width, hidden, count, top_k, metal_routing):
        super().__init__()
        self.count = count
        self.top_k = top_k
        self.metal_routing = metal_routing
        self.router = nn.Linear(width, count)
        self.up_weight = self.uniform((count, hidden, width), width)
        self.up_bias = self.uniform((count, hidden), width)
        self.norm_weight = mx.ones((count, hidden))
        self.norm_bias = mx.zeros((count, hidden))
        self.down_weight = self.uniform((count, width, hidden), hidden)
        self.down_bias = self.uniform((count, width), hidden)

    @staticmethod
    def uniform(shape, fan_in):
        bound = 1 / math.sqrt(fan_in)
        return mx.random.uniform(-bound, bound, shape)

    def __call__(self, x):
        flat = x.reshape(-1, x.shape[-1])
        logits = self.router(flat)
        custom = (self.metal_routing and self.count == 4 and self.top_k == 2
                  and flat.shape[1] == 64 and flat.dtype == mx.float32
                  and logits.dtype == mx.float32 and 1024 <= flat.shape[0] <= 8192)
        if custom:
            selected, order, experts, inverse, counts = route_top2(logits)
            routed = dispatch_features(flat, order, inverse)
        else:
            selected = mx.argsort(mx.stop_gradient(-logits), axis=-1)[:, :self.top_k]
            choices = selected.flatten()
            order = mx.argsort(choices)
            experts = choices[order]
            inverse = mx.argsort(order)
            counts = (choices[:, None] == mx.arange(self.count)).sum(axis=0)
            routed = flat[order // self.top_k]
        weights = mx.softmax(mx.take_along_axis(logits, selected, axis=-1), axis=-1)
        y = mx.gather_mm(routed[:, None, :], self.up_weight.swapaxes(-1, -2),
                         rhs_indices=experts, sorted_indices=True).squeeze(1)
        if y.dtype == mx.float32 and y.shape[1] == 128 and y.shape[0] >= 1024:
            y = fused_activation(y, self.up_bias, self.norm_weight, self.norm_bias, experts)
        else:
            y = nn.gelu(y + self.up_bias[experts])
            y = mx.fast.layer_norm(y, None, None, eps=1e-5)
            y = y * self.norm_weight[experts] + self.norm_bias[experts]
        y = mx.gather_mm(y[:, None, :], self.down_weight.swapaxes(-1, -2),
                         rhs_indices=experts, sorted_indices=True).squeeze(1)
        if custom:
            # The combine kernel also adds each route's expert output bias.
            combined = combine(y, self.down_bias, mx.stop_gradient(experts), weights, inverse)
        else:
            y = y + self.down_bias[experts]
            combined = (y[inverse].reshape(*selected.shape, -1) * weights[..., None]).sum(axis=1)

        shares = counts.astype(mx.float32) / selected.size
        balance = self.count * (shares * mx.softmax(logits, axis=-1).mean(axis=0)).sum()
        return combined.reshape(x.shape), balance, counts


class Block(nn.Module):
    def __init__(self, config, window, count, top_k, expert_hidden, metal_attention, metal_routing):
        super().__init__()
        width = config["hidden_size"]
        eps = config["layer_norm_epsilon"]
        self.ln_1 = LayerNorm(width, eps=eps)
        self.attn = Attention(config, window, metal_attention)
        self.ln_2 = LayerNorm(width, eps=eps)
        self.mlp = Experts(width, expert_hidden, count, top_k, metal_routing)

    def __call__(self, x, local_mask):
        x = x + self.attn(self.ln_1(x), local_mask)
        y, balance, counts = self.mlp(self.ln_2(x))
        return x + y, balance, counts


class TinyStoriesMoE(nn.Module):
    def __init__(self, config, experts_per_layer=None, top_k=2, expert_hidden=None, bf16_head=True,
                 metal_attention=True, metal_routing=True, metal_loss=True):
        super().__init__()
        if any(config.get(name, 0) for name in ("embed_dropout", "attention_dropout", "resid_dropout")):
            raise ValueError("This TinyStories port expects a backbone with zero dropout.")
        width = config["hidden_size"]
        layer_count = config["num_layers"]
        experts_per_layer = [4] * layer_count if experts_per_layer is None else list(experts_per_layer)
        if len(experts_per_layer) != layer_count or any(not 1 <= top_k <= n for n in experts_per_layer):
            raise ValueError("Supply one expert count per layer, each at least top_k.")
        if expert_hidden is not None and expert_hidden < 1:
            raise ValueError("Expert hidden width must be positive.")
        self.config = config
        self.experts_per_layer = experts_per_layer
        self.top_k = top_k
        self.expert_hidden = expert_hidden or 2 * width
        self.bf16_head = bf16_head
        self.metal_loss = metal_loss and supports_tiled_loss()
        self.wte = nn.Embedding(config["vocab_size"], width)
        self.wpe = nn.Embedding(config["max_position_embeddings"], width)
        self.h = [
            Block(config, config["window_size"] if kind == "local" else None, count, top_k,
                  self.expert_hidden, metal_attention, metal_routing)
            for kind, count in zip(config["attention_layers"], experts_per_layer, strict=True)
        ]
        self.ln_f = LayerNorm(width, eps=config["layer_norm_epsilon"])
        self.freeze()
        for block in self.h:
            block.mlp.unfreeze()

    def features(self, ids):
        length = ids.shape[1]
        positions = mx.arange(length)
        x = self.wte(ids) + self.wpe(positions)
        local_mask = None
        if length > self.config["window_size"]:
            distance = positions[:, None] - positions[None, :]
            local_mask = (distance >= 0) & (distance < self.config["window_size"])
        balances, counts = [], []
        for block in self.h:
            x, balance, selected = block(x, local_mask)
            balances.append(balance)
            counts.append(selected)
        return self.ln_f(x), mx.stack(balances).mean(), counts

    def project(self, x):
        if self.bf16_head:
            return x.astype(mx.bfloat16) @ self.wte.weight.astype(mx.bfloat16).T
        return self.wte.as_linear(x)

    def loss_terms(self, ids, target_indices=None, *, with_grad=True):
        """Return mean CE, balance loss, and expert counts.

        ``with_grad=False`` selects the cheaper loss-only head kernel for
        evaluation. Its value is the same, but it does not support gradients.
        """
        x, balance, counts = self.features(ids)
        hidden = x[:, :-1].reshape(-1, x.shape[-1])
        labels = ids[:, 1:].flatten()
        if target_indices is not None:
            hidden, labels = hidden[target_indices], labels[target_indices]
        if self.metal_loss and self.bf16_head and hidden.shape[1] == 64 and 2048 <= hidden.shape[0] <= 8192:
            losses = tiled_cross_entropy(hidden, self.wte.weight.astype(mx.bfloat16), labels,
                                         with_grad=with_grad)
        else:
            losses = mx.fast.cross_entropy(self.project(hidden), labels)
        return losses.mean(), balance, counts

    def generate(self, ids, new_tokens):
        room = self.config["max_position_embeddings"] - ids.shape[1]
        for _ in range(min(new_tokens, room)):
            x, _, _ = self.features(ids)
            token = self.project(x[:, -1]).argmax(axis=-1, keepdims=True)
            ids = mx.concatenate((ids, token), axis=1)
            mx.eval(ids)
            if token.item() == self.config["eos_token_id"]:
                break
        return ids


def import_torch_weights(model, state, *, backbone_only=False):
    """Map GPT-Neo and toy.ipynb tensors into the MLX layout once on the host."""
    if "lm_head.weight" in state:
        import torch

        if not torch.equal(state["lm_head.weight"], state["transformer.wte.weight"]):
            raise ValueError("Expected the TinyStories checkpoint to have a tied output head.")

    expert_keys = {
        "up_weight": "0.weight", "up_bias": "0.bias",
        "norm_weight": "2.weight", "norm_bias": "2.bias",
        "down_weight": "3.weight", "down_bias": "3.bias",
    }

    def convert(key):
        return mx.array(state[key].detach().cpu().float().numpy())

    weights = []
    for name, value in tree_flatten(model.parameters()):
        if ".mlp." not in name:
            source = "transformer." + name.replace(".attn.", ".attn.attention.")
            weights.append((name, convert(source)))
        elif backbone_only:
            weights.append((name, value))
        elif ".mlp.router." in name:
            source = "transformer." + name.replace(".mlp.router.", ".mlp.router.gate.")
            weights.append((name, convert(source)))
        else:
            prefix, part = name.split(".mlp.")
            count = model.experts_per_layer[int(prefix.split(".")[1])]
            weights.append((name, mx.stack([
                convert(f"transformer.{prefix}.mlp.experts.{i}.network.{expert_keys[part]}")
                for i in range(count)
            ])))
    model.load_weights(weights)
    mx.eval(model.parameters())


def from_torch(checkpoint=None, *, top_k=2, bf16_head=True, experts_per_layer=None, expert_hidden=None,
               metal_attention=True, metal_routing=True, metal_loss=True):
    # PyTorch is used only for reading the original HF model or notebook .pt.
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(MODEL_ID).to_dict()
    if checkpoint is None:
        state = AutoModelForCausalLM.from_pretrained(MODEL_ID).state_dict()
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if experts_per_layer is None:
            experts_per_layer = [
                sum(key.startswith(f"transformer.h.{layer}.mlp.experts.") and key.endswith(".network.0.weight")
                    for key in state)
                for layer in range(config["num_layers"])
            ]
        expert_hidden = state["transformer.h.0.mlp.experts.0.network.0.weight"].shape[0]
    model = TinyStoriesMoE(config, experts_per_layer, top_k, expert_hidden, bf16_head,
                           metal_attention, metal_routing, metal_loss)
    import_torch_weights(model, state, backbone_only=checkpoint is None)
    return model


def save_checkpoint(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": model.config,
        "experts_per_layer": model.experts_per_layer,
        "top_k": model.top_k,
        "expert_hidden": model.expert_hidden,
    }
    with NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        mx.save_safetensors(str(staging), dict(tree_flatten(model.parameters())),
                            metadata={"tiny_stories_moe": json.dumps(metadata)})
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def load_checkpoint(path, *, bf16_head=True, metal_attention=True, metal_routing=True, metal_loss=True):
    weights, metadata = mx.load(str(path), return_metadata=True)
    model = TinyStoriesMoE(**json.loads(metadata["tiny_stories_moe"]),
                           bf16_head=bf16_head, metal_attention=metal_attention,
                           metal_routing=metal_routing, metal_loss=metal_loss)
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    return model
