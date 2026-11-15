"""Mixture-of-Experts layers for swapping into a Hugging Face GPT-Neo model.

Shapes used throughout:
    B = batch, T = sequence length, C = features (d_model),
    N = B * T tokens, E = number of experts, k = experts per token.
"""

from pathlib import Path

import torch
import torch.nn as nn

CHECKPOINT_PATH = Path(__file__).with_name("tinystories_moe.pt")


class Expert(nn.Module):
    """One feed-forward expert: Linear -> GELU -> LayerNorm -> Linear.

    Every op acts on each token independently, so an expert can run on any
    subset of tokens (needed for sparse dispatch; BatchNorm would break this).
    """

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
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
            from triton_moe import route

            return route(x, self.gate.weight, self.gate.bias, self.k)
        logits = self.gate(x)
        top_logits, top_idx = torch.topk(logits, self.k, dim=-1)
        top_weights = torch.softmax(top_logits, dim=-1)
        return logits, top_weights, top_idx


class Mixture(nn.Module):
    """Sparse top-k Mixture-of-Experts layer. (B, T, C) in -> (B, T, C_out) out.

    Drop-in replacement for a GPT-Neo block's `.mlp`.
    """

    def __init__(self, input_dim, output_dim, num_experts=4, k=2, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or 2 * input_dim
        self.num_experts = num_experts
        self.output_dim = output_dim
        self.use_triton = False
        self.router = Router(input_dim, num_experts, k)
        self.experts = nn.ModuleList(
            [Expert(input_dim, hidden_dim, output_dim) for _ in range(num_experts)]
        )

    def forward(self, x):
        fused = self.use_triton and x.is_cuda
        _, top_weights, top_idx = self.router(x, fused=fused)
        if fused:
            from triton_moe import routed_experts

            return routed_experts(x, top_idx, top_weights, self.experts)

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
            out.index_add_(0, token_ids, expert(flat_x[token_ids]) * weights)

        return out.reshape(*x.shape[:-1], self.output_dim)

    def forward_dense(self, x):
        """Reference version: every expert runs on every token, unselected
        experts get weight 0. Same output as forward(), E/k times the compute.
        Use it only for testing."""
        logits, top_weights, top_idx = self.router(x)
        weights = torch.zeros_like(logits).scatter(-1, top_idx, top_weights)   # (B, T, E)
        expert_out = torch.stack([expert(x) for expert in self.experts], dim=2)  # (B, T, E, C)
        return torch.einsum("bte,btec->btc", weights, expert_out)


def replace_mlps(model, experts_per_layer, k=2, hidden_dim=None):
    """Replace each GPT-Neo block's MLP with a Mixture, in place.

    experts_per_layer: one expert count per block, e.g. [4, 2, 4, 4, 8, 4, 4, 2].
    """
    blocks = model.transformer.h
    assert len(experts_per_layer) == len(blocks), (
        f"experts_per_layer has {len(experts_per_layer)} entries, model has {len(blocks)} blocks"
    )
    for block, num_experts in zip(blocks, experts_per_layer):
        block.mlp = Mixture(
            input_dim=block.mlp.c_fc.in_features,
            output_dim=block.mlp.c_proj.out_features,
            num_experts=num_experts,
            k=k,
            hidden_dim=hidden_dim,
        )
    return model


@torch.no_grad()
def upcycle_mlps(model, input_ids, experts_per_layer, k=2, hidden_dim=None, ridge=1e-3, seed=0):
    """Replace each dense MLP with a Mixture whose experts start from the dense weights.

    Starting experts from the dense weights is called "upcycling". The dense MLP is
    64 -> 256 -> 64 and each expert is 64 -> 128 -> 64, so an expert can't hold a full
    copy. Instead each expert keeps a different random half of the dense hidden units
    (the matching rows of the first linear). Its output linear is then fitted so that
    the expert on its own approximates the whole dense MLP. Any pair of experts mixed
    with any weights then also approximates it, so the start survives the router
    changing its picks during training.

    The fit is needed because each expert has a LayerNorm between its two linears, so
    copying the dense output weights doesn't reproduce the layer. `input_ids` is a batch
    of training text: the fit maps each expert's normalized hidden units to the dense
    MLP's output on that text. `ridge` keeps the fitted weights small. A plain fit gives
    weights in the tens that cancel each other out, and the Triton kernels' bf16
    matmuls lose that cancellation. Routers keep their random initialization.
    """
    dense = [block.mlp for block in model.transformer.h]
    inputs = {}
    hooks = [mlp.register_forward_hook(lambda _m, args, _o, i=i: inputs.__setitem__(i, args[0]))
             for i, mlp in enumerate(dense)]
    model.transformer(input_ids=input_ids, use_cache=False)
    for hook in hooks:
        hook.remove()

    replace_mlps(model, experts_per_layer, k=k, hidden_dim=hidden_dim)
    generator = torch.Generator().manual_seed(seed)
    for i, (block, old) in enumerate(zip(model.transformer.h, dense)):
        mixture = block.mlp.to(old.c_fc.weight.device)
        x = inputs[i].reshape(-1, inputs[i].shape[-1])
        target = old(x)
        for expert in mixture.experts:
            up, act, norm, down = expert.network
            rows = torch.randperm(old.c_fc.out_features, generator=generator)[:up.out_features]
            rows = rows.to(x.device)
            up.weight.copy_(old.c_fc.weight[rows])
            up.bias.copy_(old.c_fc.bias[rows])

            features = torch.cat([norm(act(up(x))), torch.ones_like(x[:, :1])], dim=1)
            gram = features.T @ features
            penalty = ridge * len(features) * torch.eye(len(gram), device=gram.device)
            penalty[-1, -1] = 0  # Don't shrink the bias.
            solution = torch.linalg.solve(gram + penalty, features.T @ target)  # (H + 1, C_out)
            down.weight.copy_(solution[:-1].T)
            down.bias.copy_(solution[-1])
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


def save_checkpoint(model, moe, tokenizer_name, path=CHECKPOINT_PATH):
    """Save the weights with what's needed to rebuild the model: its config and MoE settings."""
    torch.save(
        dict(weights=model.state_dict(), config=model.config.to_dict(), moe=moe, tokenizer=tokenizer_name),
        path,
    )
    print(f"Saved {path}")


def load_checkpoint(path=CHECKPOINT_PATH):
    """Rebuild a GPT-Neo MoE saved by save_checkpoint. Returns (model, tokenizer)."""
    from transformers import AutoTokenizer, GPTNeoConfig, GPTNeoForCausalLM

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GPTNeoForCausalLM(GPTNeoConfig.from_dict(checkpoint["config"]))
    replace_mlps(model, **checkpoint["moe"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), AutoTokenizer.from_pretrained(checkpoint["tokenizer"])
