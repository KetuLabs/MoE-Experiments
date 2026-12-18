"""Inference speed of finished runs, and where the time goes inside each model, for notebooks/05.InferenceSpeed.ipynb.

Three measurements per model and device (Apple GPU "mps" or "cpu"):
    scoring      one forward pass over full 256-token stories, no cache, at several batch sizes (tokens / s):
                 the inference counterpart of the training speed in notebooks/01.MoEvsDense.ipynb
    generation   greedy decoding at batch 1: a 32-token prompt (prefill), then 128 new tokens one at a time
                 with the attention cache (decode, seconds per new token)
    breakdown    the time of each piece of the model, per layer, for both workloads (see PIECES)

How the breakdown is measured (the same way for both workloads):
    Each piece's real inputs are recorded during one forward pass (a scoring pass over 64 stories, or one decode
    step halfway through a generation), then every piece is run on its own on them: warmup, then repeats of a
    few back-to-back calls with one wait for the device at the end, median of the repeats. A replayed decode
    attention call appends to the cache, so every cache layer's state is put back after each call.
    The pieces don't add up exactly to the full pass. "other" is the full pass (timed untouched, as in the
    speed table) minus their sum: residual adds, attention-mask building, argmax and cache bookkeeping, Python
    glue. It can be slightly negative, because a piece run on its own can't overlap with its neighbours the
    way it does inside the full pass.
    Timing pieces in place instead (waiting for the device around each one) was tried and dropped: on the
    Apple GPU the waits tripled a decode step's time, so the pieces measured the waits, not the work.

The MoE layer is split into the four steps of Mixture.forward, run in the same order on the same tensors
(_moe_steps reproduces its output exactly; checked by check_moe_steps):
    router    gate, top-k and softmax
    dispatch  for every expert, find the tokens routed to it (torch.where) and gather their inputs and weights.
              torch.where has a data-dependent output size, so on a GPU it waits for the device, once per
              expert per layer
    experts   the experts' own Linear -> GELU -> Linear on their tokens
    combine   weight each expert's output and add it back into place (index_add_)

expert_scaling times the experts' arithmetic alone (no router, dispatch or combine) against dense layers,
with random weights, at widths up to 2048: what the trained models would show if they were larger.

Results go to <out>/speed.csv and <out>/breakdown.csv (one row per model, device, workload; and per layer and
piece), so the notebook redraws from saved numbers and only re-times what is missing.
"""

import os
import platform
import re
import subprocess
import time
from collections import defaultdict

import torch

from moe.model import Mixture

NAN = float("nan")

# The pieces of a model, in forward order. "mlp" is a dense model's feed-forward layer; an MoE's is split into
# router, dispatch, experts and combine.
PIECES = ["embedding", "attention", "layer_norm", "mlp", "router", "dispatch", "experts", "combine",
          "output_head", "other"]
FEED_FORWARD = ["mlp", "router", "dispatch", "experts", "combine"]
MOE_STEPS = ["router", "dispatch", "experts", "combine"]
PIECE_LABELS = {"embedding": "embeddings", "attention": "attention", "layer_norm": "layer norms",
                "mlp": "dense MLP", "router": "router", "dispatch": "dispatch", "experts": "experts",
                "combine": "combine", "output_head": "output head", "other": "other"}

# The models timed, by group: (runs folder, configs/ study, filter on results.load's table). Seed 0 of each
# setting; test loss is the mean over all of a setting's seeds.
GROUPS = {
    "moe_vs_dense": ("runs", "moe_vs_dense", None),
    "experts": ("runs", "more_experts", None),
    "top_k": ("runs", "k_selection_evenness", lambda t: t.experts == 16),
    "layouts": ("runs", "varying_experts", None),
}
# The pretrained TinyStories-1M fine-tuned with the same recipe as the pt_moe runs (only its runs folder differs).
PT_DENSE = "runs/pt_dense_lr0.001_bs64_n320000_s0"
# A second seed of one model, to check that the seed (the learned routing) does not change speed.
SEED_CHECK = "runs/moe_8-8-8-8-8-8-8-8_k2_lr0.001_bs64_n320000_d128_s1"


# ---------------------------------------------------------------------------------------------------
# Which models


def _setting(run):
    return re.sub(r"_s\d+$", "", run)


def models(configs_root="configs"):
    """The models to time, one row each: run, run_dir, groups (tuple), kind, hidden_size, shape, experts,
    top_k, test_loss (mean over the setting's seeds), seeds, active and total parameters. A pandas DataFrame."""
    import pandas as pd

    from moe import results

    tables, rows, groups = {}, {}, defaultdict(tuple)
    for group, (root, study, keep) in GROUPS.items():
        if root not in tables:
            table = results.load(root, configs_root)
            table["setting"] = table.run.map(_setting)
            losses = table.groupby("setting").test_loss.agg(["mean", "count"])
            table["test_loss_mean"] = table.setting.map(losses["mean"])
            table["seeds"] = table.setting.map(losses["count"])
            tables[root] = table
        chosen = results.in_study(tables[root], study)
        chosen = chosen[chosen.seed == 0]
        if keep is not None:
            chosen = chosen[keep(chosen)]
        for _, row in chosen.iterrows():
            rows.setdefault(row.run_dir, row.to_dict())
            groups[row.run_dir] += (group,)
    for run_dir, group in ((PT_DENSE, "pt_dense"), (SEED_CHECK, "seed_check")):
        row = results.load_run(run_dir)
        root = os.path.dirname(run_dir)
        siblings = [results.load_run(os.path.join(root, name)) for name in os.listdir(root)
                    if _setting(name) == _setting(row["run"])]
        losses = [r["test_loss"] for r in siblings if r is not None]
        row.update(test_loss_mean=sum(losses) / len(losses), seeds=len(losses))
        rows[run_dir] = row
        groups[run_dir] += (group,)
    table = pd.DataFrame([dict(row, groups=groups[run_dir]) for run_dir, row in rows.items()])
    columns = ["run", "run_dir", "groups", "kind", "hidden_size", "shape", "experts", "top_k", "alpha",
               "test_loss_mean", "seeds", "active", "non_embedding", "total_parameters"]
    table = table[columns].rename(columns={"test_loss_mean": "test_loss"})
    return table.sort_values(["hidden_size", "kind", "run"]).reset_index(drop=True)


def in_group(table, group):
    return table[table.groups.apply(lambda names: group in names)]


# ---------------------------------------------------------------------------------------------------
# Timing helpers


def _sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _time(fn, device, warmup=3, repeats=10, inner=1, warmup_s=0.0):
    """Seconds per call of fn: `repeats` measurements, each of `inner` back-to-back calls and one wait for the
    device, after at least `warmup` untimed calls and `warmup_s` seconds of them. Returns the per-call times."""
    start = time.perf_counter()
    calls = 0
    while calls < warmup or time.perf_counter() - start < warmup_s:
        fn()
        _sync(device)
        calls += 1
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(inner):
            fn()
        _sync(device)
        times.append((time.perf_counter() - start) / inner)
    return times


def _quantiles(times):
    import numpy as np
    q1, median, q3 = np.percentile(times, [25, 50, 75])
    return median, q1, q3


def machine():
    """The processor's name (e.g. Apple M5 Pro), for labelling results."""
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def tokens(tokenizer, count, path="data/TinyStories-valid.txt"):
    """The first `count` tokens of the TinyStories validation stories, joined with the end-of-text token as in
    training (the text before the file's first end-of-text, the tail of a cut-off story, is skipped).
    A (count,) LongTensor."""
    ids = []
    with open(path) as f:
        story = None
        for line in f:
            if line.strip() == "<|endoftext|>":
                if story is not None:
                    ids += tokenizer("".join(story).strip() + tokenizer.eos_token)["input_ids"]
                story = []
                if len(ids) >= count:
                    break
            elif story is not None:
                story.append(line)
    if len(ids) < count:
        raise ValueError(f"{path} has only {len(ids)} tokens, need {count}")
    return torch.tensor(ids[:count])


# ---------------------------------------------------------------------------------------------------
# The MoE layer in four steps


def _route(mixture, x):
    _, top_weights, top_idx = mixture.router(x)
    return top_weights.flatten(0, 1), top_idx.flatten(0, 1)


def _dispatch(mixture, flat_x, top_weights, top_idx):
    groups = []
    for expert_idx in range(mixture.num_experts):
        token_ids, slot = torch.where(top_idx == expert_idx)
        if token_ids.numel() == 0:
            groups.append(None)
            continue
        groups.append((token_ids, flat_x[token_ids], top_weights[token_ids, slot].unsqueeze(-1)))
    return groups


def _run_experts(mixture, groups):
    return [None if group is None else expert(group[1]) for expert, group in zip(mixture.experts, groups)]


def _combine(mixture, flat_x, groups, outputs, shape):
    out = flat_x.new_zeros(flat_x.shape[0], mixture.output_dim)
    for group, output in zip(groups, outputs):
        if group is not None:
            out.index_add_(0, group[0], (output * group[2]).to(out.dtype))
    return out.reshape(*shape[:-1], mixture.output_dim) * mixture.output_scale


def _moe_steps(mixture, x, clock=None):
    """Mixture.forward (unfused) as its four steps. clock: None, or a callable(name) giving a context manager
    that times the step."""
    step = clock or (lambda name: _NoClock())
    with step("router"):
        top_weights, top_idx = _route(mixture, x)
    with step("dispatch"):
        flat_x = x.flatten(0, 1)
        groups = _dispatch(mixture, flat_x, top_weights, top_idx)
    with step("experts"):
        outputs = _run_experts(mixture, groups)
    with step("combine"):
        return _combine(mixture, flat_x, groups, outputs, x.shape)


class _NoClock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def check_moe_steps(model, input_ids):
    """The largest difference between every MoE layer's Mixture.forward and _moe_steps on the layer's real
    input (should be 0: the same ops in the same order)."""
    inputs = {}
    hooks = [module.register_forward_pre_hook(lambda m, args: inputs.__setitem__(m, args[0]))
             for module in model.modules() if isinstance(module, Mixture)]
    with torch.inference_mode():
        model(input_ids, use_cache=False)
        for hook in hooks:
            hook.remove()
        return max(((mixture(x) - _moe_steps(mixture, x)).abs().max().item() for mixture, x in inputs.items()),
                   default=0.0)


# ---------------------------------------------------------------------------------------------------
# Locating the pieces


def _pieces(model):
    """(module, layer, piece) for every timed module; layer -1 = outside the blocks."""
    transformer = model.transformer
    found = [(transformer.wte, -1, "embedding"), (transformer.wpe, -1, "embedding")]
    for layer, block in enumerate(transformer.h):
        found += [(block.ln_1, layer, "layer_norm"), (block.attn, layer, "attention"),
                  (block.ln_2, layer, "layer_norm"),
                  (block.mlp, layer, "moe" if isinstance(block.mlp, Mixture) else "mlp")]
    found += [(transformer.ln_f, -1, "layer_norm"), (model.lm_head, -1, "output_head")]
    return found


# ---------------------------------------------------------------------------------------------------
# Scoring and generation


@torch.inference_mode()
def scoring_speed(model, ids, device, batches=(1, 8, 64), length=256, warmup=3, repeats=10):
    """Rows: one forward pass over `batch` stories of `length` tokens, for each batch size."""
    rows = []
    for batch in batches:
        x = ids[: batch * length].view(batch, length).to(device)
        times = _time(lambda: model(x, use_cache=False), device, warmup, repeats, warmup_s=1.0)
        median, q1, q3 = _quantiles(times)
        rows.append({"workload": "score", "batch": batch, "tokens_per_call": batch * length,
                     "median_s": median, "q1_s": q1, "q3_s": q3, "tokens_per_s": batch * length / median})
    return rows


def _next_token(logits):
    return logits[:, -1].argmax(-1, keepdim=True)


@torch.inference_mode()
def greedy(model, prompt, new_tokens, step_hook=None):
    """Greedy decoding with the attention cache: the prompt in one pass, then one token per pass. Returns the
    (1, prompt + new_tokens) ids. step_hook(i): called before decode step i (for tracing)."""
    out = model(prompt, use_cache=True, logits_to_keep=1)
    cache, token = out.cache, _next_token(out.logits)
    generated = [token]
    for i in range(new_tokens - 1):
        if step_hook is not None:
            step_hook(i)
        out = model(token, cache=cache, use_cache=True)
        cache, token = out.cache, _next_token(out.logits)
        generated.append(token)
    return torch.cat([prompt] + generated, dim=1)


@torch.inference_mode()
def generation_speed(model, prompt, device, new_tokens=128, warmup=2, repeats=5):
    """Rows for the prefill (the prompt in one pass) and the decode (seconds per new token, after the prompt)."""
    prompt = prompt.to(device)

    def prefill():
        out = model(prompt, use_cache=True, logits_to_keep=1)
        return out.cache, _next_token(out.logits)

    def decode(cache, token):
        for _ in range(new_tokens - 1):
            out = model(token, cache=cache, use_cache=True)
            cache, token = out.cache, _next_token(out.logits)

    for _ in range(warmup):
        decode(*prefill())
    _sync(device)
    prefill_times, decode_times = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        state = prefill()
        _sync(device)
        middle = time.perf_counter()
        decode(*state)
        _sync(device)
        prefill_times.append(middle - start)
        decode_times.append((time.perf_counter() - middle) / (new_tokens - 1))
    rows = []
    for workload, times, count in (("prefill", prefill_times, prompt.shape[1]), ("decode", decode_times, 1)):
        median, q1, q3 = _quantiles(times)
        rows.append({"workload": workload, "batch": 1, "tokens_per_call": count, "median_s": median,
                     "q1_s": q1, "q3_s": q3, "tokens_per_s": count / median})
    return rows


# ---------------------------------------------------------------------------------------------------
# Breakdowns


def _replay(model, forward, device, count, after_attention=None, warmup=2, repeats=10, inner=3):
    """Microseconds per token of every piece in every layer: runs forward() once, recording each piece's
    inputs, then times every piece on its own on them. after_attention: called after each replayed attention
    call (to undo its cache update). Rows: layer, piece, us_per_token."""
    calls = {}

    def record(module, args, kwargs):
        calls[module] = (args, kwargs)

    pieces = _pieces(model)
    hooks = [module.register_forward_pre_hook(record, with_kwargs=True) for module, _, _ in pieces]
    try:
        forward()
    finally:
        for hook in hooks:
            hook.remove()
    if after_attention is not None:
        after_attention()
    rows = []

    def add(layer, piece, fn):
        median, _, _ = _quantiles(_time(fn, device, warmup, repeats, inner))
        rows.append({"layer": layer, "piece": piece, "us_per_token": median / count * 1e6})

    for module, layer, piece in pieces:
        args, kwargs = calls[module]
        if piece == "attention" and after_attention is not None:
            add(layer, piece, lambda: (module(*args, **kwargs), after_attention()))
        elif piece != "moe":
            add(layer, piece, lambda: module(*args, **kwargs))
        else:
            mixture, hidden = module, args[0]
            top_weights, top_idx = _route(mixture, hidden)
            flat_x = hidden.flatten(0, 1)
            groups = _dispatch(mixture, flat_x, top_weights, top_idx)
            outputs = _run_experts(mixture, groups)
            add(layer, "router", lambda: _route(mixture, hidden))
            add(layer, "dispatch", lambda: _dispatch(mixture, flat_x, top_weights, top_idx))
            add(layer, "experts", lambda: _run_experts(mixture, groups))
            add(layer, "combine", lambda: _combine(mixture, flat_x, groups, outputs, hidden.shape))
    return _merge_layers(rows)


@torch.inference_mode()
def breakdown_score(model, x, device, **timing):
    """Pieces of one scoring pass over x (batch, length), in microseconds per token (without "other")."""
    return _replay(model, lambda: model(x, use_cache=False), device, x.numel(), **timing)


@torch.inference_mode()
def breakdown_decode(model, prompt, device, position=64, **timing):
    """Pieces of one decode step (batch 1, one new token) after the prompt and `position` generated tokens,
    in microseconds per token (without "other"). Each replayed attention call appends to its layer's cache
    (by concatenation, into new tensors), so every layer's cache state is put back after each call: a few
    attribute assignments, counted in attention's time."""
    out = model(prompt.to(device), use_cache=True, logits_to_keep=1)
    cache, token = out.cache, _next_token(out.logits)
    for _ in range(position):
        out = model(token, cache=cache, use_cache=True)
        cache, token = out.cache, _next_token(out.logits)
    saved = [(layer, dict(vars(layer))) for layer in cache.layers]

    def restore():
        for layer, state in saved:
            layer.__dict__.update(state)

    return _replay(model, lambda: model(token, cache=cache, use_cache=True), device, token.numel(),
                   after_attention=restore, **timing)


def _merge_layers(rows):
    """Sums rows with the same (layer, piece) (the two layer norms of a block, the two embeddings)."""
    merged = defaultdict(float)
    for row in rows:
        merged[(row["layer"], row["piece"])] += row["us_per_token"]
    return [{"layer": layer, "piece": piece, "us_per_token": value} for (layer, piece), value in merged.items()]


# ---------------------------------------------------------------------------------------------------
# One model, then all of them


def _with_other(rows, total_us):
    """rows plus an "other" row: the full pass's time minus the pieces' sum."""
    return rows + [{"layer": -1, "piece": "other", "us_per_token": total_us - sum(r["us_per_token"] for r in rows)}]


def fuse_gelu(model):
    """Replace transformers' GELU (gelu_new: the tanh approximation, written as seven separate operations) with
    PyTorch's fused version of the same formula, the one the MoE's experts use, so dense MLPs and experts are
    timed with the same activation. Returns how many were replaced. Outputs match to float rounding
    (checked by check_fused_gelu)."""
    from transformers.activations import NewGELUActivation

    swaps = [(parent, name) for parent in model.modules() for name, child in parent.named_children()
             if isinstance(child, NewGELUActivation)]
    for parent, name in swaps:
        setattr(parent, name, torch.nn.GELU(approximate="tanh"))
    return len(swaps)


@torch.inference_mode()
def check_fused_gelu(run_dir, count=4 * 256):
    """The largest difference in logits between a run with transformers' GELU and with the fused one (CPU)."""
    from moe.models import load_run

    model, tokenizer, _ = load_run(run_dir)
    x = tokens(tokenizer, count).view(4, -1)
    before = model(x, use_cache=False).logits
    fuse_gelu(model)
    return (model(x, use_cache=False).logits - before).abs().max().item()


def rescore(table, devices=("mps", "cpu"), out="inference", **settings):
    """Re-times scoring only (scoring_speed) for every model in `table`, replacing its rows in <out>/speed.csv;
    the generation and breakdown rows are kept."""
    import pandas as pd
    from moe.models import load_run

    path = os.path.join(out, "speed.csv")
    speed = pd.read_csv(path)
    for i, (run_dir, run) in enumerate(zip(table.run_dir, table.run)):
        for device in devices:
            model, tokenizer, _ = load_run(run_dir)
            fuse_gelu(model)
            model.to(device)
            rows = scoring_speed(model, tokens(tokenizer, 64 * 256), device, **settings)
            keep = speed[(speed.run == run) & (speed.device == device)].iloc[0]
            info = {key: keep[key] for key in ("run", "device", "machine", "cpu_threads", "torch")}
            speed = speed[~((speed.run == run) & (speed.device == device) & (speed.workload == "score"))]
            speed = pd.concat([speed, pd.DataFrame([dict(info, **row) for row in rows])], ignore_index=True)
            speed.to_csv(path, index=False)
            del model
            if device == "mps":
                torch.mps.empty_cache()
        print(f"\r{i + 1}/{len(table)} rescored: {run}" + " " * 10, end="", flush=True)
    print()
    refresh_score_other(out)
    return speed


def refresh_score_other(out="inference", batch=64):
    """Recomputes the scoring breakdown's "other" rows in <out>/breakdown.csv from the scoring times now in
    <out>/speed.csv (the breakdown is taken at batch 64), after rescore() has replaced them."""
    import pandas as pd

    speed = pd.read_csv(os.path.join(out, "speed.csv"))
    path = os.path.join(out, "breakdown.csv")
    pieces = pd.read_csv(path)
    rows = speed[(speed.workload == "score") & (speed.batch == batch)]
    total_us = (rows.median_s / rows.tokens_per_call * 1e6).set_axis(pd.MultiIndex.from_frame(rows[["run", "device"]]))
    score = pieces.workload == "score"
    measured = pieces[score & (pieces.piece != "other")].groupby(["run", "device"]).us_per_token.sum()
    other = score & (pieces.piece == "other")
    keys = pd.MultiIndex.from_frame(pieces.loc[other, ["run", "device"]])
    pieces.loc[other, "us_per_token"] = (total_us.reindex(keys) - measured.reindex(keys)).to_numpy()
    pieces.to_csv(path, index=False)
    return pieces


def measure(run_dir, device, batches=(1, 8, 64), length=256, prompt_tokens=32, new_tokens=128,
            breakdown_batch=64, repeats=10):
    """Every measurement for one finished run on one device, with the fused GELU (fuse_gelu) in any dense MLP.
    Returns (speed rows, breakdown rows).
    The decode breakdown is taken halfway through the generation (prompt + new_tokens / 2 tokens cached)."""
    from moe.models import load_run

    model, tokenizer, _ = load_run(run_dir)
    fuse_gelu(model)
    model.to(device)
    ids = tokens(tokenizer, max(max(batches), breakdown_batch) * length)
    prompt = ids[:prompt_tokens].unsqueeze(0)
    speed = scoring_speed(model, ids, device, batches, length, repeats=repeats)
    speed += generation_speed(model, prompt, device, new_tokens, repeats=max(3, repeats // 2))

    def total_us(workload, batch=1):
        row = next(r for r in speed if r["workload"] == workload and r["batch"] == batch)
        return row["median_s"] / row["tokens_per_call"] * 1e6

    x = ids[: breakdown_batch * length].view(breakdown_batch, length).to(device)
    score_rows = _with_other(breakdown_score(model, x, device, repeats=repeats), total_us("score", breakdown_batch))
    decode_rows = _with_other(breakdown_decode(model, prompt, device, new_tokens // 2, repeats=repeats),
                              total_us("decode"))
    breakdown = [dict(row, workload="score") for row in score_rows]
    breakdown += [dict(row, workload="decode") for row in decode_rows]
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return speed, breakdown


def sweep(table, devices=("mps", "cpu"), out="inference", rerun=False, **settings):
    """Measures every model in `table` (from models()) on every device, saving after each one to
    <out>/speed.csv and <out>/breakdown.csv. Models already in the files are skipped unless rerun=True.
    settings: passed to measure()."""
    import pandas as pd

    os.makedirs(out, exist_ok=True)
    speed_path, breakdown_path = os.path.join(out, "speed.csv"), os.path.join(out, "breakdown.csv")
    speed = pd.read_csv(speed_path) if os.path.exists(speed_path) and not rerun else pd.DataFrame()
    breakdown = pd.read_csv(breakdown_path) if os.path.exists(breakdown_path) and not rerun else pd.DataFrame()
    done = set(zip(speed.run, speed.device)) if len(speed) else set()
    todo = [(run_dir, run, device) for device in devices for run_dir, run in zip(table.run_dir, table.run)
            if (run, device) not in done]
    label = machine()
    threads = torch.get_num_threads()
    start = time.time()
    for i, (run_dir, run, device) in enumerate(todo):
        speed_rows, breakdown_rows = measure(run_dir, device, **settings)
        info = {"run": run, "device": device, "machine": label, "cpu_threads": threads,
                "torch": torch.__version__}
        speed = pd.concat([speed, pd.DataFrame([dict(info, **row) for row in speed_rows])], ignore_index=True)
        breakdown = pd.concat([breakdown, pd.DataFrame([{"run": run, "device": device, **row}
                                                        for row in breakdown_rows])], ignore_index=True)
        speed.to_csv(speed_path, index=False)
        breakdown.to_csv(breakdown_path, index=False)
        elapsed = time.time() - start
        print(f"\r{i + 1}/{len(todo)} done ({elapsed / 60:.1f} min, about "
              f"{elapsed / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left): {device} {run}" + " " * 10,
              end="", flush=True)
    if todo:
        print()
    return load_results(out)


def load_results(out="inference"):
    """(speed, breakdown) DataFrames saved by sweep()."""
    import pandas as pd

    return (pd.read_csv(os.path.join(out, "speed.csv")), pd.read_csv(os.path.join(out, "breakdown.csv")))


# ---------------------------------------------------------------------------------------------------
# Experts vs. dense feed-forward layers, without the routing, at widths beyond the trained models

SCALING_WIDTHS = (64, 128, 256, 512, 1024, 2048)


@torch.inference_mode()
def expert_scaling(device, widths=SCALING_WIDTHS, experts=8, k=2, tokens=64 * 256, depth=8, warmup=5,
                   repeats=15):
    """The feed-forward arithmetic alone, with random weights, as in the from-scratch models but at any width h:
        dense_full     one MLP 4h wide (the MoE's size)
        dense_active   one MLP h wide (the MoE's work per token)
        experts        the MoE's 8 experts, each h/2 wide, with 2 per token, run on their tokens already
                       grouped: no router, dispatch or combine
    Scoring: one layer, `tokens` tokens at once, spread evenly over the experts (each gets tokens * k / experts).
    Generation: one token through a stack of `depth` such layers, as in a real model, so that the weights don't
    all stay in the CPU's or GPU's cache between calls; each call routes the token to a fresh random pair of
    experts in every layer, as different tokens would be. Times are per token and per layer.
    Rows: device, workload, hidden_size, layer, us_per_token."""
    from moe.model import Expert

    torch.manual_seed(0)
    rows = []

    def record(workload, h, name, fn, count, layers, inner):
        median, _, _ = _quantiles(_time(fn, device, warmup, repeats, inner))
        rows.append({"device": device, "workload": workload, "hidden_size": h, "layer": name,
                     "us_per_token": median * 1e6 / count / layers})

    for h in widths:
        # Scoring: one layer of each kind.
        dense = {"dense_full": Expert(h, 4 * h, h).to(device).eval(),
                 "dense_active": Expert(h, h, h).to(device).eval()}
        bank = [Expert(h, h // 2, h).to(device).eval() for _ in range(experts)]
        x = torch.randn(tokens, h, device=device)
        groups = [torch.randn(tokens * k // experts, h, device=device) for _ in bank]
        for name, layer in dense.items():
            record("score", h, name, lambda layer=layer: layer(x), tokens, 1, 3)
        record("score", h, "experts", lambda: [expert(group) for expert, group in zip(bank, groups)], tokens, 1, 3)
        del dense, bank, x, groups

        # Generation: one token through `depth` layers of each kind.
        stacks = {"dense_full": [Expert(h, 4 * h, h).to(device).eval() for _ in range(depth)],
                  "dense_active": [Expert(h, h, h).to(device).eval() for _ in range(depth)]}
        banks = [[Expert(h, h // 2, h).to(device).eval() for _ in range(experts)] for _ in range(depth)]
        routes = [[torch.randperm(experts)[:k].tolist() for _ in range(depth)] for _ in range(64)]
        token = torch.randn(1, h, device=device)
        step = [0]

        def run_experts():
            route = routes[step[0] % len(routes)]
            step[0] += 1
            for bank, chosen in zip(banks, route):
                for index in chosen:
                    bank[index](token)

        for name, stack in stacks.items():
            record("decode", h, name, lambda stack=stack: [layer(token) for layer in stack], 1, depth, 20)
        record("decode", h, "experts", run_experts, 1, depth, 20)
        del stacks, banks, token
        if device == "mps":
            torch.mps.empty_cache()
    return rows


def experts_vs_dense(devices=("mps", "cpu"), out="inference", rerun=False, **settings):
    """expert_scaling on every device, saved to <out>/experts_vs_dense.csv; reads the file if it exists (and
    rerun is False)."""
    import pandas as pd

    path = os.path.join(out, "experts_vs_dense.csv")
    if os.path.exists(path) and not rerun:
        return pd.read_csv(path)
    rows = []
    for device in devices:
        print(f"timing feed-forward layers on {device}", flush=True)
        rows += expert_scaling(device, **settings)
    table = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    table.to_csv(path, index=False)
    return table


# ---------------------------------------------------------------------------------------------------
# Tables


# One color per piece, in stacking order (embedding first). The dense MLP and the experts share a color: both
# are the feed-forward matrix multiplications. Checked with the dataviz palette validator (adjacent pairs, light
# mode): passes, with a contrast warning, so the bars carry their shares as text and there is a table view.
PIECE_COLORS = {"embedding": "#0fa3c9", "attention": "#2f5f9e", "layer_norm": "#9a7fd1", "router": "#d99a2b",
                "dispatch": "#b8332e", "experts": "#e87a3a", "mlp": "#e87a3a", "combine": "#8f4510",
                "output_head": "#2a9d6f", "other": "#e6e6e6"}
STACK = ["embedding", "attention", "layer_norm", "mlp", "router", "dispatch", "experts", "combine", "output_head",
         "other"]
WORKLOAD_LABELS = {"score": "scoring, batch 64 x 256 tokens", "decode": "generation, one new token at batch 1"}
DEVICE_LABELS = {"mps": "Apple GPU (MPS)", "cpu": "CPU"}


def label(row):
    """A short name for a model: its kind and width, or its expert layout and k."""
    seed = re.search(r"_s(\d+)$", row.run)
    seed = f", seed {seed.group(1)}" if seed and seed.group(1) != "0" else ""
    if row.kind in ("dense_full", "dense_active", "moe"):
        return f"{row.kind} h={row.hidden_size}{seed}"
    if row.kind == "pt_dense":
        return "pretrained dense"
    experts = row.shape.split("-")
    shape = f"{experts[0]} experts" if len(set(experts)) == 1 else row.shape
    return f"{shape}, k={row.top_k}"


def throughput(speed, device, workload, batch=1):
    """Tokens per second of every run for one device and workload (batch: for scoring), indexed by run."""
    rows = speed[(speed.device == device) & (speed.workload == workload) & (speed.batch == batch)]
    return rows.set_index("run").tokens_per_s


def per_piece(breakdown, device, workload):
    """Microseconds per token of every piece, summed over layers: one row per run, one column per piece."""
    rows = breakdown[(breakdown.device == device) & (breakdown.workload == workload)]
    return rows.groupby(["run", "piece"]).us_per_token.sum().unstack("piece").reindex(columns=STACK)


def summary(table, speed):
    """One row per model: test loss, active parameters, and tokens per second for scoring (batch 1 and 64) and
    generation (prefill, decode) on every device measured."""
    import pandas as pd

    out = pd.DataFrame({"model": [label(row) for row in table.itertuples()], "test loss": table.test_loss.values,
                        "active params": table.active.values}, index=table.run)
    for device in sorted(speed.device.unique(), reverse=True):
        for workload, batch, name in (("score", 1, "score b1"), ("score", 64, "score b64"),
                                      ("prefill", 1, "prefill"), ("decode", 1, "decode")):
            out[(f"{device} {name}")] = out.index.map(throughput(speed, device, workload, batch))
    return out.reset_index(drop=True)


def seed_check(table, speed):
    """Tokens per second of the two seeds of SEED_CHECK's setting, for every device and workload, and their
    ratio (1 = the seed doesn't matter)."""
    second = os.path.basename(SEED_CHECK)
    first = re.sub(r"_s\d+$", "_s0", second)
    rows = speed[speed.run.isin([first, second])]
    out = rows.pivot_table(index=["device", "workload", "batch"], columns="run", values="tokens_per_s")
    out = out[[first, second]]
    out.columns = ["seed 0", "seed 1"]
    out["seed 1 / seed 0"] = out["seed 1"] / out["seed 0"]
    return out


# ---------------------------------------------------------------------------------------------------
# Plots (matplotlib, imported when called)


def _frontier(xs, ys):
    """The points no other point beats on both speed (higher x) and loss (lower y), sorted by x."""
    points = sorted(zip(xs, ys), key=lambda p: (-p[0], p[1]))
    best, front = float("inf"), []
    for x, y in points:
        if y < best:
            front.append((x, y))
            best = y
    return sorted(front)


def _number(v, _=None):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def _kilo(ax, axis="x"):
    import matplotlib.pyplot as plt
    getattr(ax, axis + "axis").set_major_formatter(plt.FuncFormatter(_number))


def _log_ticks(ax, axis="x"):
    """Plain-number ticks (1k, not 10^3) on a log axis, denser when it spans less: call after drawing."""
    import math

    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

    lo, hi = getattr(ax, f"get_{axis}lim")()
    span = math.log10(hi / lo)
    subs = range(1, 10) if span < 1 else (1, 2, 3, 5) if span < 1.6 else (1, 2, 5)
    which = getattr(ax, axis + "axis")
    which.set_major_locator(LogLocator(base=10, subs=subs))
    which.set_major_formatter(FuncFormatter(_number))
    which.set_minor_locator(NullLocator())


def _legend_below(fig, handles, ncol=None, inches=0.42):
    """A one-row legend under the panels, after the layout is set: lifts the panels to make room."""
    from moe.dynamics import TEXT_2

    bottom = fig.subplotpars.bottom + inches / fig.get_figheight()
    fig.subplots_adjust(bottom=bottom)
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles), frameon=False, fontsize=8.5,
               labelcolor=TEXT_2, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.6)


def _unit(workload):
    """(scale from microseconds, unit) for time per token: µs for scoring, ms for generation."""
    return (1.0, "µs") if workload == "score" else (1e-3, "ms")


def _amount(value, unit):
    return f"{value:,.0f} {unit}" if value >= 100 else f"{value:.1f} {unit}" if value >= 1 else f"{value:.2f} {unit}"


# ---- The model's pieces

def plot_model_diagram():
    """The pieces every model's time is split into, in the order a token passes through them (top), and the four
    steps inside an MoE feed-forward layer (bottom). The colors are the ones every breakdown figure uses."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    from moe.dynamics import TEXT, TEXT_2, _headline

    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 64)
    ax.axis("off")
    white_text = {"attention", "dispatch", "combine", "output_head", "embedding"}

    def box(x, y, w, h, title, note=None, piece=None, shadow=False):
        color = PIECE_COLORS[piece] if piece else "#f2f2f2"
        if shadow:
            for offset in (1.6, 0.8):
                ax.add_patch(FancyBboxPatch((x + offset, y + offset), w, h, boxstyle="round,pad=0,rounding_size=1",
                                            facecolor=color, alpha=0.45, edgecolor="white", linewidth=1.2))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", facecolor=color,
                                    edgecolor="white", linewidth=1.5))
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.5, fontweight="bold",
                color="white" if piece in white_text else TEXT)
        if note:
            ax.text(x + w / 2, y - 1.3, note, ha="center", va="top", fontsize=8, color=TEXT_2, linespacing=1.35)

    def arrow(x0, x1, y):
        ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color=TEXT_2, lw=1, shrinkA=0,
                                                          shrinkB=0))

    # Top: the whole model.
    y, h = 46, 7
    ax.text(1, 61.5, "The whole model: one pass, from the tokens so far to a score for every possible next word",
            fontsize=10, color=TEXT, fontweight="bold")
    ax.add_patch(Rectangle((28.5, 35.5), 60, 21.5, facecolor="none", edgecolor=TEXT_2, linestyle=(0, (3, 3)),
                           linewidth=0.9))
    ax.text(29.5, 55.4, "repeated in each of the 8 blocks (layers)", fontsize=8, color=TEXT_2, va="center")
    tops = [(1, 10, "token ids", "the story so far", None),
            (14, 11, "embeddings", "a vector per token\n(word + position)", "embedding"),
            (30, 10, "layer norm", "rescales each\nvector", "layer_norm"),
            (43, 11, "attention", "mixes in what the\nearlier tokens say", "attention"),
            (57, 10, "layer norm", "rescales each\nvector", "layer_norm"),
            (70, 17, "feed-forward", "a small network applied\nto each token on its own:\n"
                                     "one dense MLP, or an MoE", "mlp"),
            (91, 10, "layer norm", "rescales each\nvector", "layer_norm"),
            (104, 12, "output head", "vector -> a score for\neach of 50,257 words", "output_head"),
            (119, 10.5, "next word", "the highest score\n(generation)", None)]
    for x, w, title, note, piece in tops:
        box(x, y, w, h, title, note, piece)
    for (x0, w0, *_), (x1, *_) in zip(tops, tops[1:]):
        arrow(x0 + w0, x1, y + h / 2)

    # Bottom: inside an MoE feed-forward layer.
    ax.add_patch(FancyBboxPatch((9, 2), 112, 27, boxstyle="round,pad=0,rounding_size=1.5", facecolor="#fafafa",
                                edgecolor="#e6e6e6", linewidth=1))
    ax.plot([70, 9.5], [35.5, 29], color=TEXT_2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.plot([87, 120.5], [35.5, 29], color=TEXT_2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(11, 26.5, "Inside an MoE feed-forward layer: four steps (a dense layer is only the experts step, "
                      "done by one big MLP for every token)", fontsize=9.5, color=TEXT, fontweight="bold")
    y, h = 14, 7
    bottoms = [(11, 9, "tokens", "their vectors", None, False),
               (24, 20, "router", "scores the E experts for each\ntoken, keeps the best k, and\n"
                                  "turns their scores into weights", "router", False),
               (48, 20, "dispatch", "for each expert: finds which\ntokens chose it and copies\n"
                                    "them out (on a GPU, waits once\nper expert to count them)", "dispatch", False),
               (72, 20, "experts", "each expert, a small MLP,\nruns on its own tokens only:\n"
                                   "the actual arithmetic", "experts", True),
               (97, 20, "combine", "multiplies each output by\nits weight and adds it back\n"
                                   "into its token's row", "combine", False)]
    for x, w, title, note, piece, shadow in bottoms:
        box(x, y, w, h, title, note, piece, shadow)
    for (x0, w0, *_), (x1, *_) in zip(bottoms, bottoms[1:]):
        arrow(x0 + w0, x1, y + h / 2)
    _headline(fig, "The pieces each model's time is split into",
              sub="Colors as in every breakdown below. Everything between the pieces (the residual additions, "
                  "building the attention mask, updating the cache, picking the next word) is counted as \"other\".",
              top=0.9, tight=False)
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.0, top=0.9)
    return fig


# ---- Intelligence against speed

def _scratch_panel(ax, data):
    from matplotlib.lines import Line2D

    from moe.dynamics import TEXT_2
    from moe.results import KIND_COLORS, KIND_LABELS

    trio = in_group(data, "moe_vs_dense")
    handles = []
    for kind in ("dense_full", "moe", "dense_active"):
        rows = trio[trio.kind == kind].sort_values("hidden_size")
        color = KIND_COLORS[kind]
        ax.plot(rows.tps, rows.test_loss, color=color, linewidth=2, alpha=0.45, zorder=2)
        ax.scatter(rows.tps, rows.test_loss, s=64, color=color, edgecolors="white", linewidths=2, zorder=3)
        left = kind == "dense_full"
        for row in rows.itertuples():
            ax.annotate(f"h={row.hidden_size}", (row.tps, row.test_loss), xytext=(-7, -11) if left else (7, 4),
                        textcoords="offset points", ha="right" if left else "left", fontsize=8, color=TEXT_2)
        handles.append(Line2D([], [], color=color, marker="o", linewidth=2, label=KIND_LABELS[kind]))
    return trio, handles


def _pretrained_panel(ax, data):
    from matplotlib.lines import Line2D

    from moe.dynamics import CATEGORICAL, MUTED, TEXT, TEXT_2

    pre = data[data.kind.isin(["pt_moe", "pt_dense"])]
    layouts = in_group(pre, "layouts")
    ax.scatter(layouts.tps, layouts.test_loss, s=36, color=MUTED, edgecolors="white", linewidths=1.5, zorder=2)
    for group, column, color, shown in (("experts", "experts", CATEGORICAL[0], None),
                                        ("top_k", "top_k", CATEGORICAL[1], {2, 4, 16})):
        rows = in_group(pre, group).sort_values(column)
        ax.plot(rows.tps, rows.test_loss, color=color, linewidth=2, alpha=0.5, zorder=3)
        ax.scatter(rows.tps, rows.test_loss, s=48, color=color, edgecolors="white", linewidths=1.5, zorder=4)
        for row in rows.itertuples():
            value = getattr(row, column)
            if shown is None or value in shown:
                last = column == "top_k" and value == max(shown)
                ax.annotate(f"{'E' if column == 'experts' else 'k'}={value}", (row.tps, row.test_loss),
                            xytext=(0, -14) if last else (6, -10 if column == "top_k" else 4),
                            textcoords="offset points", ha="center" if last else "left", fontsize=8,
                            color=TEXT_2)
    dense = pre[pre.kind == "pt_dense"]
    ax.scatter(dense.tps, dense.test_loss, s=140, marker="*", color=TEXT, edgecolors="white", linewidths=1,
               zorder=5)
    handles = [Line2D([], [], color=CATEGORICAL[0], marker="o", linewidth=2, label="E experts per layer (k = 2)"),
               Line2D([], [], color=CATEGORICAL[1], marker="o", linewidth=2, label="k experts per token (E = 16)"),
               Line2D([], [], color=MUTED, marker="o", linewidth=0, label="other expert layouts (k = 2)"),
               Line2D([], [], color=TEXT, marker="*", markersize=11, linewidth=0, label="pretrained dense")]
    return pre, handles


def plot_loss_vs_speed(table, speed, family="scratch", device="mps", headline=None):
    """Test loss against speed, every model a point, for one family of models: "scratch" (the MoE and its two
    dense matches, trained from scratch at three widths) or "pretrained" (the pretrained backbone, h = 64, with
    more experts, a larger k, other layouts, and the dense model they started from). Left: generation (new
    tokens per second at batch 1). Right: scoring 64 stories at once. Dashed: the frontier, the models no other
    model in the panel beats on both loss and speed."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from moe.dynamics import TEXT_2, _headline, _style

    data = table[~table.groups.apply(lambda g: "seed_check" in g)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), sharey=True)
    for ax, (workload, batch, title, unit) in zip(axes, [
            ("decode", 1, "Generation: one new token at a time", "new tokens per second (log scale)"),
            ("score", 64, "Scoring: 64 stories of 256 tokens at once", "tokens per second (log scale)")]):
        rows = data.assign(tps=data.run.map(throughput(speed, device, workload, batch))).dropna(subset=["tps"])
        points, handles = (_scratch_panel if family == "scratch" else _pretrained_panel)(ax, rows)
        front = _frontier(points.tps, points.test_loss)
        if len(front) > 1:
            ax.plot(*zip(*front), color=TEXT_2, linestyle="--", linewidth=1, zorder=1)
        ax.set_xscale("log")
        ax.margins(x=0.12)
        _log_ticks(ax)
        _style(ax, title, unit, "test loss (lower is better)" if ax is axes[0] else None)
    handles.append(Line2D([], [], color=TEXT_2, linestyle="--", linewidth=1, label="frontier"))
    name = "from scratch" if family == "scratch" else "pretrained backbone"
    _headline(fig, headline or f"Test loss against speed ({name})",
              sub=f"{DEVICE_LABELS.get(device, device)}. Each point is one model; down and to the right is "
                  "better (lower loss, faster).", top=0.84)
    _legend_below(fig, handles)
    return fig


# ---- Speed of the MoE and its dense matches

def plot_speed(table, speed, workload="decode", headline=None):
    """Tokens per second of the MoE and its two dense matches at each width, on the GPU (left) and the CPU
    (right), for one workload: "decode" (generation) or "score" (batch 64). The note on each width compares the
    MoE with dense_active, which does the same feed-forward arithmetic per token."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    from moe.dynamics import MOE, TEXT_2, _headline, _style
    from moe.results import KIND_COLORS, KIND_LABELS

    kinds = ["dense_full", "moe", "dense_active"]
    trio = in_group(table, "moe_vs_dense")
    sizes = sorted(trio.hidden_size.unique())
    batch = 64 if workload == "score" else 1
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), squeeze=False)
    height = 0.26
    for ax, device in zip(axes[0], ("mps", "cpu")):
        tps = throughput(speed, device, workload, batch)
        values = trio.assign(tps=trio.run.map(tps)).pivot_table(index="hidden_size", columns="kind", values="tps")
        for i, kind in enumerate(kinds):
            ys = np.arange(len(sizes)) + (i - 1) * height
            ax.barh(ys, values[kind], height=height * 0.85, color=KIND_COLORS[kind], zorder=3)
            for y, value in zip(ys, values[kind]):
                ax.annotate(_number(round(value, -2) if value >= 1000 else round(value)), (value, y), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
        for y, h in enumerate(sizes):
            ratio = values.loc[h, "dense_active"] / values.loc[h, "moe"]
            note = f"MoE {ratio:.1f}x slower" if ratio >= 1.05 else (
                f"MoE {1 / ratio:.1f}x faster" if ratio <= 0.95 else "MoE about as fast")
            ax.annotate(note, (values.loc[h].max(), y), xytext=(42, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=MOE, fontweight="bold")
        ax.set_yticks(range(len(sizes)), [f"h = {h}" for h in sizes])
        ax.invert_yaxis()
        ax.set_xlim(0, values.values.max() * 1.6)
        _kilo(ax)
        _style(ax, DEVICE_LABELS.get(device, device),
               "tokens per second" if workload == "score" else "new tokens per second")
        ax.grid(False, axis="y")
    what = WORKLOAD_LABELS[workload]
    _headline(fig, headline or f"Speed of the MoE and its dense matches: {what}",
              sub="Longer is faster. The orange note compares the MoE with dense_active, which does the same "
                  "feed-forward arithmetic per token.", top=0.8)
    _legend_below(fig, [Patch(color=KIND_COLORS[k], label=KIND_LABELS[k]) for k in kinds])
    return fig


def plot_batch_scaling(table, speed, devices=("mps", "cpu")):
    """Scoring tokens per second against batch size (stories of 256 tokens), one panel per width and device."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from moe.dynamics import TEXT_2, _headline, _style
    from moe.results import KIND_COLORS, KIND_LABELS

    kinds = ["dense_full", "moe", "dense_active"]
    trio = in_group(table, "moe_vs_dense")
    sizes = sorted(trio.hidden_size.unique())
    rows = speed[(speed.workload == "score") & speed.run.isin(trio.run)].merge(trio[["run", "kind", "hidden_size"]])
    batches = sorted(rows.batch.unique())
    fig, axes = plt.subplots(len(devices), len(sizes), figsize=(12.5, 3 * len(devices)), squeeze=False,
                             sharey="row")
    for r, device in enumerate(devices):
        for c, h in enumerate(sizes):
            ax = axes[r][c]
            for kind in kinds:
                line = rows[(rows.device == device) & (rows.hidden_size == h) & (rows.kind == kind)]
                line = line.sort_values("batch")
                ax.plot(line.batch, line.tokens_per_s, color=KIND_COLORS[kind], marker="o", linewidth=2,
                        markersize=5, zorder=3)
            ax.set_xscale("log", base=2)
            ax.set_xticks(batches, [str(b) for b in batches])
            ax.set_xlim(batches[0] * 0.8, batches[-1] * 1.25)
            ax.set_ylim(bottom=0)
            _kilo(ax, "y")
            _style(ax, f"{DEVICE_LABELS.get(device, device)}, h = {h}", "batch size (stories)" if r else None,
                   "tokens per second" if c == 0 else None)
    _headline(fig, "Scoring speed as the batch grows",
              sub="One forward pass over full 256-token stories, no cache. Higher is faster.", top=0.88)
    _legend_below(fig, [Line2D([], [], color=KIND_COLORS[k], marker="o", linewidth=2, label=KIND_LABELS[k])
                        for k in kinds])
    return fig


# ---- Where the time goes

def plot_breakdown(table, breakdown, runs, workload="decode", headline=None):
    """Each model's time per token, split into its pieces (summed over the 8 layers), on the GPU (left) and the
    CPU (right), for one workload. Bar length is time, so longer is slower; the percentages are each piece's
    share and the number at the end is the measured time of the full pass. A negative "other" (the pieces,
    timed one at a time, add up to more than the full pass; see the module docstring) is drawn as 0."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from moe.dynamics import TEXT, TEXT_2, _headline, _style

    scale, unit = _unit(workload)
    names = dict(zip(table.run, [label(row) for row in table.itertuples()]))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.4 * len(runs) + 2.2), squeeze=False, sharey=True)
    present = set()
    for ax, device in zip(axes[0], ("mps", "cpu")):
        raw = per_piece(breakdown, device, workload).reindex(runs) * scale
        pieces = raw.fillna(0).clip(lower=0)
        totals = raw.sum(axis=1)
        widest = pieces.sum(axis=1).max()
        for y, run in enumerate(runs):
            left = 0.0
            share_of = pieces.loc[run].sum()
            for piece in STACK:
                value = pieces.loc[run, piece]
                if value <= 0:
                    continue
                present.add(piece)
                ax.barh(y, value, left=left, height=0.72, color=PIECE_COLORS[piece], edgecolor="white",
                        linewidth=1.2, hatch="///" if piece == "other" else None, zorder=3)
                if value >= 0.08 * widest:
                    dark = piece in ("attention", "dispatch", "combine", "output_head")
                    ax.text(left + value / 2, y, f"{value / share_of:.0%}", ha="center", va="center", fontsize=7.5,
                            color="white" if dark else TEXT, zorder=4)
                left += value
            ax.annotate(_amount(totals.loc[run], unit), (left, y), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT_2)
        ax.set_yticks(range(len(runs)), [names.get(run, run) for run in runs])
        ax.invert_yaxis()
        ax.set_xlim(0, widest * 1.18)
        _style(ax, DEVICE_LABELS.get(device, device), f"{unit} per token (longer is slower)")
        ax.grid(False, axis="y")
    handles = [Patch(facecolor=PIECE_COLORS[p], hatch="///" if p == "other" else None, edgecolor="white",
                     label=("dense MLP / experts" if p in ("mlp", "experts") else PIECE_LABELS[p]))
               for p in STACK if p in present and not (p == "mlp" and "experts" in present)]
    height = 0.4 * len(runs) + 2.2
    _headline(fig, headline or f"Where the time goes: {WORKLOAD_LABELS[workload]}",
              sub="Time per token, summed over the 8 layers; percentages are shares of each bar.",
              top=1 - 0.95 / height, tight=False)
    fig.subplots_adjust(left=0.13, right=0.98, wspace=0.08, top=1 - 1.25 / height, bottom=0.95 / height)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               labelcolor=TEXT_2, bbox_to_anchor=(0.5, 0.0))
    return fig


def _rest(pieces):
    return pieces[["embedding", "layer_norm", "other"]].clip(lower=0).sum(axis=1)


def plot_piece_scaling(table, breakdown, workload="score"):
    """How each piece's time per token grows with the width, for the MoE and its two dense matches, on the GPU
    (top row) and the CPU (bottom row): attention, the feed-forward layer (an MoE's four steps together), the
    output head, and the rest (embeddings, layer norms, other). Log scales; the panels of a row share their y
    axis, so the pieces compare directly."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from moe.dynamics import TEXT_2, _headline, _style
    from moe.results import KIND_COLORS, KIND_LABELS

    kinds = ["dense_full", "moe", "dense_active"]
    trio = in_group(table, "moe_vs_dense")
    sizes = sorted(trio.hidden_size.unique())
    scale, unit = _unit(workload)
    columns = [("attention", lambda p: p.attention), ("feed-forward layer", lambda p: p[FEED_FORWARD].sum(axis=1)),
               ("output head", lambda p: p.output_head), ("everything else", _rest)]
    fig, axes = plt.subplots(2, len(columns), figsize=(13, 6.2), squeeze=False, sharey="row")
    for r, device in enumerate(("mps", "cpu")):
        pieces = per_piece(breakdown, device, workload) * scale
        for c, (name, value) in enumerate(columns):
            ax = axes[r][c]
            for kind in kinds:
                runs = trio[trio.kind == kind].sort_values("hidden_size").run
                line = value(pieces.reindex(runs).fillna(0)).values
                ax.plot(sizes, line, color=KIND_COLORS[kind], marker="o", linewidth=2, markersize=5, zorder=3)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(sizes, [str(h) for h in sizes])
            ax.set_xlim(sizes[0] * 0.8, sizes[-1] * 1.25)
            _style(ax, name if r == 0 else None, "width h" if r == 1 else None,
                   f"{DEVICE_LABELS.get(device, device)}\n{unit} per token" if c == 0 else None)
        _log_ticks(axes[r][0], "y")
    _headline(fig, f"Each piece's time as the models widen: {WORKLOAD_LABELS[workload]}",
              sub="Top: GPU. Bottom: CPU. Log scales; each row shares its y axis, so a higher line costs more.",
              top=0.88)
    _legend_below(fig, [Line2D([], [], color=KIND_COLORS[k], marker="o", linewidth=2, label=KIND_LABELS[k])
                        for k in kinds])
    return fig


# ---- Inside the MoE layer

def plot_moe_steps(table, breakdown, workload="decode", device="mps", headline=None):
    """The MoE layer's time per token (summed over the 8 layers), stacked by step, as the number of experts
    grows (left, k = 2) and as k grows (right, 16 experts), on the pretrained backbone (h = 64). The dashed line
    is the pretrained dense model's whole MLP, for comparison."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from moe.dynamics import TEXT, TEXT_2, _headline, _style

    scale, unit = _unit(workload)
    sweeps = [("experts", "experts", "E: experts per layer (k = 2)"), ("top_k", "top_k", "k: experts per token (E = 16)")]
    pieces = per_piece(breakdown, device, workload) * scale
    dense_mlp = pieces.mlp.get(os.path.basename(PT_DENSE), float("nan"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.1), gridspec_kw={"width_ratios": [1, 1.8]}, sharey=True)
    for ax, (group, column, xlabel) in zip(axes, sweeps):
        rows = in_group(table, group).sort_values(column)
        xs = list(rows[column])
        steps = pieces.reindex(rows.run)[MOE_STEPS].fillna(0).values
        bottom = [0.0] * len(xs)
        for i, step in enumerate(MOE_STEPS):
            ax.bar(range(len(xs)), steps[:, i], bottom=bottom, width=0.72, color=PIECE_COLORS[step],
                   edgecolor="white", linewidth=1, zorder=3)
            bottom = [b + v for b, v in zip(bottom, steps[:, i])]
        for i in {0, len(xs) - 1}:
            ax.annotate(_amount(bottom[i], unit), (i, bottom[i]), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT_2)
        if dense_mlp == dense_mlp:
            ax.axhline(dense_mlp, color=TEXT, linestyle="--", linewidth=1, zorder=4)
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        _style(ax, xlabel, None, f"{unit} per token" if ax is axes[0] else None)
        ax.grid(False, axis="x")
    handles = [Patch(color=PIECE_COLORS[s], label=PIECE_LABELS[s]) for s in MOE_STEPS]
    handles.append(Line2D([], [], color=TEXT, linestyle="--", linewidth=1, label=f"the dense model's whole MLP ({_amount(dense_mlp, unit)})"))
    _headline(fig, headline or f"Inside the MoE layer: {WORKLOAD_LABELS[workload]}, {DEVICE_LABELS.get(device, device)}",
              sub="Pretrained backbone (h = 64), summed over the 8 layers. The experts split the dense MLP, so "
                  "k = 16 of 16 does the dense layer's arithmetic.", top=0.84)
    _legend_below(fig, handles)
    return fig


def plot_layers(table, breakdown, runs, device="mps", workload="decode"):
    """Time per token of each block (attention, layer norms, feed-forward pieces), one panel per model, with
    each layer's expert count under its bar."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from moe.dynamics import TEXT_2, _headline, _style

    scale, unit = _unit(workload)
    names = dict(zip(table.run, [label(row) for row in table.itertuples()]))
    shapes = dict(zip(table.run, table["shape"]))
    rows = breakdown[(breakdown.device == device) & (breakdown.workload == workload) & (breakdown.layer >= 0)]
    fig, axes = plt.subplots(1, len(runs), figsize=(4.3 * len(runs), 3.8), squeeze=False, sharey=True)
    stack = [p for p in STACK if p not in ("embedding", "output_head", "other")]
    present = set()
    for ax, run in zip(axes[0], runs):
        layers = rows[rows.run == run].pivot_table(index="layer", columns="piece", values="us_per_token",
                                                   aggfunc="sum").reindex(columns=stack).fillna(0) * scale
        bottom = [0.0] * len(layers)
        for piece in stack:
            values = layers[piece].values
            if values.sum() <= 0:
                continue
            present.add(piece)
            ax.bar(layers.index, values, bottom=bottom, width=0.72, color=PIECE_COLORS[piece], edgecolor="white",
                   linewidth=1.2, zorder=3)
            bottom = [b + v for b, v in zip(bottom, values)]
        experts = shapes.get(run, "dense").split("-")
        ticks = [f"{i}\n{e}" for i, e in enumerate(experts)] if experts != ["dense"] else [str(i) for i in layers.index]
        ax.set_xticks(list(layers.index), ticks, fontsize=8)
        _style(ax, names.get(run, run), "layer (and its number of experts)" if experts != ["dense"] else "layer",
               f"{unit} per token" if ax is axes[0][0] else None)
        ax.grid(False, axis="x")
    handles = [Patch(facecolor=PIECE_COLORS[p], label="dense MLP / experts" if p in ("mlp", "experts")
                     else PIECE_LABELS[p]) for p in stack if p in present and not (p == "mlp" and "experts" in present)]
    _headline(fig, f"Time per layer: {WORKLOAD_LABELS.get(workload, workload)}, {DEVICE_LABELS.get(device, device)}",
              sub="Same 48 experts in total, placed differently, next to the dense model.", top=0.82)
    _legend_below(fig, handles)
    return fig


# ---- Experts against a dense layer, routing left out

def experts_speedup(table, breakdown, scaling):
    """How many times faster the experts' arithmetic is than a dense layer's (dense time / experts time), against
    dense_full (same size) and dense_active (same work per token), from the trained models (their "mlp" and
    "experts" pieces) and from the random-weight layers of expert_scaling. One row per source, device, workload,
    width and comparison."""
    import pandas as pd

    rows = []
    trio = in_group(table, "moe_vs_dense")
    for device in ("mps", "cpu"):
        for workload in ("score", "decode"):
            pieces = per_piece(breakdown, device, workload)
            for h, group in trio.groupby("hidden_size"):
                run = dict(zip(group.kind, group.run))
                experts = pieces.loc[run["moe"], "experts"]
                for kind in ("dense_full", "dense_active"):
                    rows.append({"source": "trained", "device": device, "workload": workload, "hidden_size": h,
                                 "against": kind, "speedup": pieces.loc[run[kind], "mlp"] / experts})
    for (device, workload, h), group in scaling.groupby(["device", "workload", "hidden_size"]):
        times = dict(zip(group.layer, group.us_per_token))
        for kind in ("dense_full", "dense_active"):
            rows.append({"source": "random weights", "device": device, "workload": workload, "hidden_size": h,
                         "against": kind, "speedup": times[kind] / times["experts"]})
    return pd.DataFrame(rows)


def plot_experts_vs_dense(scaling):
    """The experts' arithmetic alone against a dense feed-forward layer, as the width grows (expert_scaling, random
    weights, h = 64 to 2048): how many times faster the experts are than dense_full (same size, 4x their
    arithmetic) and dense_active (same arithmetic). Rows: scoring and generation; columns: GPU and CPU."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from moe.dynamics import TEXT_2, _headline, _style
    from moe.results import KIND_COLORS, KIND_LABELS

    widths = sorted(scaling.hidden_size.unique())
    times = scaling.pivot_table(index=["device", "workload", "hidden_size"], columns="layer", values="us_per_token")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7), sharex=True, sharey=True)
    for r, workload in enumerate(("score", "decode")):
        for c, device in enumerate(("mps", "cpu")):
            ax = axes[r][c]
            ax.axhspan(0.3, 1, color="#f4f4f4", zorder=0)
            ax.annotate("experts slower", (widths[-1], 0.37), ha="right", fontsize=8, color=TEXT_2)
            for value, text in ((4, "4x less arithmetic"), (1, "same arithmetic")):
                ax.axhline(value, color=TEXT_2, linestyle=":", linewidth=1, zorder=1)
                ax.annotate(text, (widths[0], value), xytext=(0, 3), textcoords="offset points", fontsize=7.5,
                            color=TEXT_2)
            rows = times.loc[(device, workload)]
            for kind in ("dense_full", "dense_active"):
                speedup = rows[kind] / rows.experts
                ax.plot(speedup.index, speedup.values, color=KIND_COLORS[kind], linewidth=2, marker="o",
                        markersize=5, zorder=3)
                ax.annotate(f"{speedup.values[-1]:.1f}x", (speedup.index[-1], speedup.values[-1]), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_xticks(widths, [str(w) for w in widths])
            ax.set_xlim(widths[0] * 0.8, widths[-1] * 1.4)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}x"))
            title = f"{DEVICE_LABELS.get(device, device)}: {'scoring' if workload == 'score' else 'generation'}"
            _style(ax, title, "width h" if r == 1 else None,
                   "how many times faster\nthe experts are" if c == 0 else None)
    for ax in axes.flat:
        ax.set_ylim(0.3, 8)
        ax.set_yticks([0.5, 1, 2, 4])
    handles = [Line2D([], [], color=KIND_COLORS[k], marker="o", linewidth=2, label=f"experts vs. {KIND_LABELS[k]}")
               for k in ("dense_full", "dense_active")]
    _headline(fig, "The experts alone against a dense layer, as the width grows",
              sub="Router, dispatch and combine left out. Random weights: 8 experts of width h/2, 2 per token, "
                  "against one MLP 4h wide (dense_full) or h wide (dense_active).", top=0.89)
    _legend_below(fig, handles)
    return fig
