"""Mixture-of-Experts layers for swapping into a Hugging Face GPT-Neo model.

Shapes used throughout:
    B = batch, T = sequence length, C = features (d_model),
    N = B * T tokens, E = number of experts, k = experts per token.
"""

import torch
import torch.nn as nn


class Expert(nn.Module):
    """One feed-forward expert: Linear -> GELU (tanh approximation) -> Linear.

    The same structure as GPT-Neo's dense MLP (c_fc -> gelu_new -> c_proj), so MoE and dense
    models differ only in routing and width, not in the feed-forward architecture.
    Every op acts on each token independently, so an expert can run on any
    subset of tokens (needed for sparse dispatch).
    """

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(approximate="tanh"),  # = transformers' gelu_new, GPT-Neo's MLP activation
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.network(x)


class Router(nn.Module):
    """Top-k router.

    Returns (logits, top_weights, top_idx):
        logits      (..., E)  raw scores, kept for a load-balancing loss later
        top_weights (..., k)  softmax over the k selected logits (sums to 1)
        top_idx     (..., k)  indices of the selected experts
    """

    def __init__(self, input_dim, num_experts, k):
        super().__init__()
        assert 1 <= k <= num_experts, f"need 1 <= k <= num_experts, got k={k}, E={num_experts}"
        self.k = k
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x, fused=False):
        if fused:
            from moe.kernels.experts import route

            return route(x, self.gate.weight, self.gate.bias, self.k)
        # The router always runs in float32, also under bf16 autocast (as in Switch Transformers):
        # bf16 logits would make near-ties in the top-k choice flip at random. A no-op without autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self.gate(x.float())
        top_logits, top_idx = torch.topk(logits, self.k, dim=-1)
        top_weights = torch.softmax(top_logits, dim=-1)
        return logits, top_weights, top_idx


class Mixture(nn.Module):
    """Sparse top-k Mixture-of-Experts layer. (B, T, C) in -> (B, T, C_out) out.

    Drop-in replacement for a GPT-Neo block's `.mlp`.
    """

    def __init__(self, input_dim, output_dim, num_experts=4, k=2, hidden_dim=None, output_scale=1.0):
        super().__init__()
        hidden_dim = hidden_dim or 2 * input_dim
        self.num_experts = num_experts
        self.output_dim = output_dim
        # Multiplies the layer's output. 1 (the default): the k chosen experts are averaged (weights sum to 1).
        # top_k: they are summed at their router weights times k, as partitioned experts would be in the dense MLP.
        self.output_scale = output_scale
        self.use_triton = False
        self.router = Router(input_dim, num_experts, k)
        self.experts = nn.ModuleList(
            [Expert(input_dim, hidden_dim, output_dim) for _ in range(num_experts)]
        )

    def forward(self, x):
        fused = self.use_triton and x.is_cuda
        _, top_weights, top_idx = self.router(x, fused=fused)
        if fused:
            from moe.kernels.experts import routed_experts

            return routed_experts(x, top_idx, top_weights, self.experts) * self.output_scale

        # Flatten batch and time: every token is handled independently.
        flat_x = x.flatten(0, 1)                    # (N, C)
        top_weights = top_weights.flatten(0, 1)     # (N, k)
        top_idx = top_idx.flatten(0, 1)             # (N, k)
        out = flat_x.new_zeros(flat_x.shape[0], self.output_dim)

        # For each expert: find the tokens that picked it (and in which slot),
        # run it on just those tokens, weight, and add back into place.
        for expert_idx, expert in enumerate(self.experts):
            token_ids, slot = torch.where(top_idx == expert_idx)
            if token_ids.numel() == 0:
                continue
            weights = top_weights[token_ids, slot].unsqueeze(-1)    # (n, 1)
            # .to(out.dtype): under bf16 autocast the expert returns bf16, but `out` is float32.
            out.index_add_(0, token_ids, (expert(flat_x[token_ids]) * weights).to(out.dtype))

        return out.reshape(*x.shape[:-1], self.output_dim) * self.output_scale

    def forward_dense(self, x):
        """Reference version: every expert runs on every token, unselected
        experts get weight 0. Same output as forward(), E/k times the compute.
        Use it only for testing."""
        logits, top_weights, top_idx = self.router(x)
        weights = torch.zeros_like(logits).scatter(-1, top_idx, top_weights)   # (B, T, E)
        expert_out = torch.stack([expert(x) for expert in self.experts], dim=2)  # (B, T, E, C)
        return torch.einsum("bte,btec->btc", weights, expert_out) * self.output_scale


def replace_mlps(model, experts_per_layer, k=2, hidden_dim=None, scale_by_top_k=False):
    """Replace each GPT-Neo block's MLP with a Mixture, in place.

    experts_per_layer: one expert count per block, e.g. [4, 2, 4, 4, 8, 4, 4, 2].
    k: experts per token, one number for every block or a list with one entry per block.
    hidden_dim: each expert's hidden width. None (the default) partitions the block's dense MLP:
        its hidden width (256 in TinyStories-1M) is split evenly over the block's experts, so a block
        with E experts gets experts of width dense_width / E and the experts together have the dense
        MLP's size. That width must divide evenly by E. An explicit hidden_dim gives every expert
        that width instead.
    scale_by_top_k: multiply each layer's output by its k. The router's k weights sum to 1, so by default
        the chosen experts are averaged; scaled, they are summed with weights that sum to k, and a layer
        using all of its partitioned experts (k = E) works at the dense MLP's scale.
    """
    blocks = model.transformer.h
    assert len(experts_per_layer) == len(blocks), (
        f"experts_per_layer has {len(experts_per_layer)} entries, model has {len(blocks)} blocks"
    )
    k_per_layer = [k] * len(blocks) if isinstance(k, int) else k
    assert len(k_per_layer) == len(blocks), f"k has {len(k_per_layer)} entries, model has {len(blocks)} blocks"
    for layer, (block, num_experts, layer_k) in enumerate(zip(blocks, experts_per_layer, k_per_layer)):
        dense_width = block.mlp.c_fc.out_features
        if hidden_dim is None:
            assert dense_width % num_experts == 0, (
                f"layer {layer}: the dense MLP's hidden width {dense_width} does not split evenly "
                f"into {num_experts} experts"
            )
        dense_weights = block.mlp.c_fc.weight.numel() + block.mlp.c_proj.weight.numel()
        block.mlp = Mixture(
            input_dim=block.mlp.c_fc.in_features,
            output_dim=block.mlp.c_proj.out_features,
            num_experts=num_experts,
            k=layer_k,
            hidden_dim=hidden_dim if hidden_dim is not None else dense_width // num_experts,
        )
        if scale_by_top_k:
            block.mlp.output_scale = float(layer_k)
        if hidden_dim is None:
            # A partition must not add or lose weights. Biases are left out: each expert keeps its own
            # output bias, so E experts have (E - 1) more output biases than the dense MLP.
            expert_weights = sum(param.numel() for name, param in block.mlp.experts.named_parameters()
                                 if name.endswith("weight"))
            assert expert_weights == dense_weights, (
                f"layer {layer}: experts have {expert_weights} weights, the dense MLP has {dense_weights}"
            )
    return model


def check_mixture(mixture, x, atol=1e-6):
    """Sanity checks with answers known in advance.

    1. Sparse forward() matches the dense reference forward_dense().
    2. The router gets a non-zero gradient (it can learn).
    """
    mixture.zero_grad()
    sparse = mixture(x)
    dense = mixture.forward_dense(x)
    sparse.sum().backward()
    grad = mixture.router.gate.weight.grad
    return {
        "matches_dense": torch.allclose(sparse, dense, atol=atol),
        "max_diff": (sparse - dense).abs().max().item(),
        "router_grad_norm": 0.0 if grad is None else grad.norm().item(),
    }


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def parameter_counts(model):
    """Parameter counts for comparing architectures fairly.

    total:      every parameter (the tied output head counts once).
    active:     parameters used per token: a layer with E experts and top-k runs k of them.
    non_embedding / non_embedding_active: the same without token and position embeddings,
    which are 86% of TinyStories-1M (50,257 x 64) and hide differences between architectures.
    """
    total = count_parameters(model)
    inactive = 0
    for module in model.modules():
        if isinstance(module, Mixture):
            inactive += count_parameters(module.experts) * (module.num_experts - module.router.k) // module.num_experts
    embeddings = count_parameters(model.transformer.wte) + count_parameters(model.transformer.wpe)
    return {"total": total, "active": total - inactive,
            "non_embedding": total - embeddings, "non_embedding_active": total - inactive - embeddings}


def set_trainable(model, experts_only):
    """experts_only=True: train only the MoE layers (routers + experts); False: train everything."""
    model.requires_grad_(not experts_only)
    for module in model.modules():
        if isinstance(module, Mixture):
            module.requires_grad_(True)


def save_checkpoint(model, moe, tokenizer_name, path):
    """Save the weights plus what's needed to rebuild the model: its config and replace_mlps settings."""
    torch.save(dict(weights=model.state_dict(), config=model.config.to_dict(), moe=moe, tokenizer=tokenizer_name),
               path)


def load_checkpoint(path):
    """Rebuild a GPT-Neo MoE saved by save_checkpoint. Returns (model, tokenizer)."""
    from transformers import AutoTokenizer, GPTNeoConfig, GPTNeoForCausalLM

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GPTNeoForCausalLM(GPTNeoConfig.from_dict(checkpoint["config"]))
    replace_mlps(model, **checkpoint["moe"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), AutoTokenizer.from_pretrained(checkpoint["tokenizer"])
