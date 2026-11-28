"""Checks for the load-balancing loss (train.track_balance and train(load_balance_alpha=...)).

Uses a tiny randomly initialized GPT-Neo MoE (no downloads, no dataset), so it checks the
mechanics, not training quality. Runs on CPU, and also on CUDA when one is available.

    python tests/test_balance.py              # CUDA uses torch.compile's default (Inductor) backend
    python tests/test_balance.py --aot-eager  # CUDA compiles with aot_eager: Dynamo tracing, no C/Triton build
                                              # (use when Inductor can't build, e.g. missing Python.h)

The test_* functions also run under pytest (python -m pytest tests/).
"""

import os
import sys

import torch
from torch.utils.data import DataLoader
from transformers import GPTNeoConfig, GPTNeoForCausalLM

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from moe import replace_mlps  # noqa: E402
from train import track_balance, train  # noqa: E402


def ketu_track_balance(blocks):
    """Reference: Ketu's _track_balance, copied unchanged from cuda-optimizations, moe/packed_train.py.

    Each layer's value is E * sum_e(share of tokens routed to e * mean router probability
    of e). It is 1 when tokens are spread evenly and grows as routing collapses. Returns
    (balance, hooks): balance[layer] is refreshed on every training forward pass.
    """
    balance = [None] * len(blocks)

    def track(layer):
        def hook(router, _args, output):
            if router.training:
                logits, _, choices = output
                experts = logits.shape[-1]
                ids = torch.arange(experts, device=logits.device)
                shares = (choices.reshape(-1, 1) == ids).float().mean(0)
                balance[layer] = experts * (shares * logits.softmax(-1).mean((0, 1))).sum()
        return hook

    hooks = [block.mlp.router.register_forward_hook(track(layer)) for layer, block in enumerate(blocks)]
    return balance, hooks


def tiny_moe(seed=0):
    """4-layer GPT-Neo (hidden 16, vocab 100) with [4, 2, 4, 8] experts per layer, top-2 routing."""
    torch.manual_seed(seed)
    cfg = GPTNeoConfig(vocab_size=100, max_position_embeddings=64, hidden_size=16, num_layers=4,
                       num_heads=2, attention_types=[[["global", "local"], 2]], window_size=8)
    return replace_mlps(GPTNeoForCausalLM(cfg), [4, 2, 4, 8], k=2)


def random_ids(seed=0):
    return torch.randint(0, 100, (3, 20), generator=torch.Generator().manual_seed(seed))


def remove(hooks):
    for hook in hooks:
        hook.remove()


def test_matches_ketu():
    """Same per-layer values as Ketu's function on the same forward pass."""
    model = tiny_moe().train()
    mine, mine_hooks = track_balance(model)
    ketu, ketu_hooks = ketu_track_balance(model.transformer.h)
    model(input_ids=random_ids())
    remove(mine_hooks + ketu_hooks)

    diff = max(abs(a.item() - b.item()) for a, b in zip(mine, ketu))
    print("per-layer:", [round(v.item(), 5) for v in mine], " max diff vs Ketu:", diff)
    assert diff < 1e-6
    # Layer 2 has 2 experts and k=2: every token uses both, so it is perfectly balanced.
    assert abs(mine[1].item() - 1.0) < 1e-6


def test_gradient_reaches_router_and_eval_is_ignored():
    """The balance loss gives the router a gradient; eval-mode passes don't overwrite the values."""
    model = tiny_moe().train()
    balance, hooks = track_balance(model)
    model(input_ids=random_ids())
    torch.stack(balance).mean().backward()
    grad = model.transformer.h[0].mlp.router.gate.weight.grad.norm().item()
    print("router gate grad norm from balance loss:", grad)
    assert grad > 0

    before = [v.item() for v in balance]
    model.eval()
    with torch.no_grad():
        model(input_ids=random_ids(seed=1))
    remove(hooks)
    assert [v.item() for v in balance] == before


def test_even_routing_gives_one():
    """Hand-made router output with equal probabilities and evenly spread choices -> exactly 1."""
    model = tiny_moe().train()
    balance, hooks = track_balance(model)
    router = model.transformer.h[0].mlp.router
    hook_fn = next(iter(router._forward_hooks.values()))
    remove(hooks)

    logits = torch.zeros(2, 5, 4)                                  # equal probability for all 4 experts
    choices = (torch.arange(40).reshape(2, 5, 4)[..., :2] % 4)     # every expert chosen equally often
    hook_fn(router, None, (logits, None, choices))
    print("even routing ->", balance[0].item())
    assert abs(balance[0].item() - 1.0) < 1e-6


def loader():
    data = [{"input_ids": x, "attention_mask": torch.ones_like(x), "labels": x}
            for x in torch.randint(0, 100, (8, 32), generator=torch.Generator().manual_seed(2))]
    return DataLoader(data, batch_size=4,
                      collate_fn=lambda b: {k: torch.stack([d[k] for d in b]) for k in b[0]})


def train_once(alpha, device):
    """Train a fresh tiny MoE for 2 epochs; return (first router's weights, hooks left on routers)."""
    model = tiny_moe(seed=1)
    torch.manual_seed(2)
    train(model, loader(), loader(), device, epochs=2, lr=1e-2, log_every=0, load_balance_alpha=alpha)
    left = sum(len(block.mlp.router._forward_hooks) for block in model.transformer.h)
    weights = model.transformer.h[0].mlp.router.gate.weight.detach().float().cpu()
    return weights, left


def check_train_loop(device):
    """alpha=0 is reproducible; alpha>0 changes the router; train() removes its hooks."""
    w0, _ = train_once(0.0, device)
    w0_again, _ = train_once(0.0, device)
    w1, left = train_once(0.5, device)
    # CUDA kernels aren't bit-for-bit deterministic, so allow a small tolerance there.
    same = torch.equal(w0, w0_again) if device == "cpu" else torch.allclose(w0, w0_again, atol=1e-4)
    changed = not torch.allclose(w0, w1)
    print(f"[{device}] alpha=0 reproducible: {same}; alpha=0.5 changes router: {changed}; "
          f"hooks left after train(): {left}")
    assert same and changed and left == 0


def test_train_loop_cpu():
    check_train_loop("cpu")


def test_train_loop_cuda():
    if not torch.cuda.is_available():
        print("no CUDA device, skipped")
        return
    check_train_loop("cuda")


def use_aot_eager():
    """Make model.compile() (called by train.setup_cuda) use the aot_eager backend."""
    compile_module = torch.nn.Module.compile
    torch.nn.Module.compile = lambda self, *args, **kwargs: compile_module(self, backend="aot_eager")


if __name__ == "__main__":
    if "--aot-eager" in sys.argv:
        use_aot_eager()
    tests = [test_matches_ketu, test_gradient_reaches_router_and_eval_is_ignored,
             test_even_routing_gives_one, test_train_loop_cpu, test_train_loop_cuda]
    for test in tests:
        print(f"--- {test.__name__}")
        test()
    print("ALL OK")
