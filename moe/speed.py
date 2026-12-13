"""Inference speed of finished runs, and where the time goes inside each model, for InferenceSpeed.ipynb.

Three measurements per model and device (Apple GPU "mps" or "cpu"):
    scoring      one forward pass over full 256-token stories, no cache, at several batch sizes (tokens / s):
                 the inference counterpart of the training speed in MoEvsDense.ipynb
    generation   greedy decoding at batch 1: a 32-token prompt (prefill), then 128 new tokens one at a time
                 with the attention cache (decode, seconds per new token)
    breakdown    the time of each piece of the model, per layer, for both workloads (see PIECES)

How the breakdown is measured (the same way for both workloads):
    Each piece's real inputs are recorded during one forward pass (a scoring pass over 64 stories, or one decode
    step halfway through a generation), then every piece is run on its own on them: warmup, then repeats of a
    few back-to-back calls with one wait for the device at the end, median of the repeats. A replayed decode
    attention call appends to the cache, so the cache is cropped back after each call (a cheap slice).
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
PT_DENSE = "runs_v2_full_width_experts/pt_dense_lr0.001_bs64_n320000_s0"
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


def _time(fn, device, warmup=3, repeats=10, inner=1):
    """Seconds per call of fn: `repeats` measurements, each of `inner` back-to-back calls and one wait for the
    device, after `warmup` untimed calls. Returns the list of per-call times."""
    for _ in range(warmup):
        fn()
    _sync(device)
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
        times = _time(lambda: model(x, use_cache=False), device, warmup, repeats)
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


def measure(run_dir, device, batches=(1, 8, 64), length=256, prompt_tokens=32, new_tokens=128,
            breakdown_batch=64, repeats=10):
    """Every measurement for one finished run on one device. Returns (speed rows, breakdown rows).
    The decode breakdown is taken halfway through the generation (prompt + new_tokens / 2 tokens cached)."""
    from moe.models import load_run

    model, tokenizer, _ = load_run(run_dir)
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
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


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


def plot_loss_vs_speed(table, speed, device="mps", workload="decode", batch=1, headline=None):
    """Test loss against tokens per second, every model a point. Left: the from-scratch MoE and its two dense
    matches at three widths. Right: the pretrained backbone (h = 64) with more experts, a larger k, other
    layouts, and the pretrained dense model. The dashed line is the frontier: no model is both faster and
    better than a point on it."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from moe.dynamics import CATEGORICAL, MUTED, TEXT, TEXT_2, _headline, _style
    from moe.results import KIND_COLORS

    tps = throughput(speed, device, workload, batch)
    data = table[~table.groups.apply(lambda g: "seed_check" in g)].assign(tps=table.run.map(tps))
    data = data.dropna(subset=["tps"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    unit = "tokens per second, log scale" if workload != "decode" else "new tokens per second, log scale"

    ax = axes[0]
    trio = in_group(data, "moe_vs_dense")
    handles = []
    for kind in ("dense_full", "moe", "dense_active"):
        rows = trio[trio.kind == kind].sort_values("hidden_size")
        color = KIND_COLORS[kind]
        ax.plot(rows.tps, rows.test_loss, color=color, linewidth=2, alpha=0.5, zorder=2)
        ax.scatter(rows.tps, rows.test_loss, s=64, color=color, edgecolors="white", linewidths=2, zorder=3)
        left = kind == "dense_full"
        for row in rows.itertuples():
            ax.annotate(f"h={row.hidden_size}", (row.tps, row.test_loss), xytext=(-7 if left else 7, -11 if left else 4),
                        textcoords="offset points", ha="right" if left else "left", fontsize=8, color=TEXT_2)
        handles.append(Line2D([], [], color=color, marker="o", linewidth=2, label=kind))
    ax.set_xscale("log")
    ax.margins(x=0.12)
    _log_ticks(ax)
    _style(ax, "From scratch: MoE vs. its dense matches", unit, "test loss (lower is better)")
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=TEXT_2, loc="best")

    ax = axes[1]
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
                            textcoords="offset points", ha="center" if last else "left", fontsize=8, color=TEXT_2)
    dense = pre[pre.kind == "pt_dense"]
    ax.scatter(dense.tps, dense.test_loss, s=120, marker="*", color=TEXT, edgecolors="white", linewidths=1,
               zorder=5)
    front = _frontier(pre.tps, pre.test_loss)
    ax.plot(*zip(*front), color=TEXT_2, linestyle="--", linewidth=1, zorder=1)
    ax.set_xscale("log")
    _log_ticks(ax)
    _style(ax, "Pretrained backbone (h = 64)", unit)
    ax.legend(handles=[Line2D([], [], color=CATEGORICAL[0], marker="o", linewidth=2, label="number of experts (k = 2)"),
                       Line2D([], [], color=CATEGORICAL[1], marker="o", linewidth=2, label="k (16 experts)"),
                       Line2D([], [], color=MUTED, marker="o", linewidth=0, label="expert layouts (k = 2)"),
                       Line2D([], [], color=TEXT, marker="*", markersize=10, linewidth=0, label="pretrained dense"),
                       Line2D([], [], color=TEXT_2, linestyle="--", linewidth=1, label="frontier")],
              frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper right")
    where = WORKLOAD_LABELS.get(workload, workload) if workload != "score" else f"scoring at batch {batch}"
    _headline(fig, headline or "Test loss against inference speed",
              sub=f"{where}, {DEVICE_LABELS.get(device, device)}. Down and to the right is better: lower loss, "
                  "faster.", top=0.84)
    return fig


def plot_throughput(table, speed, devices=("mps", "cpu")):
    """Tokens per second of the MoE and its two dense matches at each width: scoring (batch 64) and generation,
    on each device. The note on each width compares the MoE with dense_active, which does the same feed-forward
    work per token."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    from moe.dynamics import MOE, TEXT_2, _headline, _style
    from moe.results import KIND_COLORS

    kinds = ["dense_full", "moe", "dense_active"]
    trio = in_group(table, "moe_vs_dense")
    sizes = sorted(trio.hidden_size.unique())
    workloads = [("score", 64), ("decode", 1)]
    fig, axes = plt.subplots(len(devices), 2, figsize=(12.5, 2.9 * len(devices)), squeeze=False)
    height = 0.26
    for r, device in enumerate(devices):
        for c, (workload, batch) in enumerate(workloads):
            ax = axes[r][c]
            tps = throughput(speed, device, workload, batch)
            values = trio.assign(tps=trio.run.map(tps)).pivot_table(index="hidden_size", columns="kind",
                                                                    values="tps")
            for i, kind in enumerate(kinds):
                ys = np.arange(len(sizes)) + (i - 1) * height
                ax.barh(ys, values[kind], height=height * 0.85, color=KIND_COLORS[kind], zorder=3)
                for y, value in zip(ys, values[kind]):
                    ax.annotate(f"{value / 1000:.1f}k" if value >= 1000 else f"{value:.0f}", (value, y),
                                xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
            for y, h in enumerate(sizes):
                ratio = values.loc[h, "dense_active"] / values.loc[h, "moe"]
                note = f"MoE {ratio:.1f}x slower" if ratio >= 1.05 else (
                    f"MoE {1 / ratio:.1f}x faster" if ratio <= 0.95 else "MoE about as fast")
                ax.annotate(note, (values.loc[h].max(), y), xytext=(46, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=MOE, fontweight="bold")
            ax.set_yticks(range(len(sizes)), [f"h = {h}" for h in sizes])
            ax.invert_yaxis()
            ax.set_xlim(0, values.values.max() * 1.6)
            _kilo(ax)
            unit = "tokens per second" if workload == "score" else "new tokens per second"
            _style(ax, f"{DEVICE_LABELS.get(device, device)}: {WORKLOAD_LABELS[workload]}", unit)
            ax.grid(False, axis="y")
    _headline(fig, "Inference speed of the MoE and its dense matches",
              sub="\"slower\" / \"faster\" compares the MoE with dense_active, which does the same feed-forward "
                  "work per token.", top=0.88)
    fig.legend(handles=[Patch(color=KIND_COLORS[k], label=k) for k in kinds], frameon=False, fontsize=8.5,
               labelcolor=TEXT_2, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 0.995))
    return fig


def plot_batch_scaling(table, speed, devices=("mps", "cpu")):
    """Scoring tokens per second against batch size (stories of 256 tokens), one panel per width and device."""
    import matplotlib.pyplot as plt

    from moe.dynamics import _headline, _label_ends, _style
    from moe.results import KIND_COLORS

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
            ys, names = [], []
            for kind in kinds:
                line = rows[(rows.device == device) & (rows.hidden_size == h) & (rows.kind == kind)]
                line = line.sort_values("batch")
                ax.plot(line.batch, line.tokens_per_s, color=KIND_COLORS[kind], marker="o", linewidth=2,
                        markersize=5, zorder=3)
                ys.append(list(line.tokens_per_s))
                names.append(kind)
            ax.set_xscale("log", base=2)
            ax.set_xticks(batches, [str(b) for b in batches])
            ax.set_xlim(batches[0] * 0.8, batches[-1] * 3.2)
            _kilo(ax, "y")
            _style(ax, f"{DEVICE_LABELS.get(device, device)}, h = {h}", "batch size (stories)" if r else None,
                   "tokens per second" if c == 0 else None)
            _label_ends(ax, batches, ys, names)
    _headline(fig, "Scoring speed as the batch grows",
              sub="One forward pass over full 256-token stories, no cache.", top=0.86)
    return fig


def plot_breakdown(table, breakdown, runs, device="mps", workloads=("score", "decode"), headline=None):
    """Where the time goes: each model's time split into its pieces (summed over layers), as shares of the
    pieces' total, with the total in microseconds per token at the end of each bar. A negative "other" (see the
    module docstring) is drawn as 0."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from moe.dynamics import TEXT, TEXT_2, _headline, _style

    names = dict(zip(table.run, [label(row) for row in table.itertuples()]))
    fig, axes = plt.subplots(1, len(workloads), figsize=(12.5, 0.42 * len(runs) + 1.9), squeeze=False,
                             sharey=True)
    present = set()
    for ax, workload in zip(axes[0], workloads):
        pieces = per_piece(breakdown, device, workload).reindex(runs).fillna(0).clip(lower=0)
        totals = per_piece(breakdown, device, workload).reindex(runs).sum(axis=1)
        shares = pieces.div(pieces.sum(axis=1), axis=0)
        for y, run in enumerate(runs):
            left = 0.0
            for piece in STACK:
                share = shares.loc[run, piece]
                if share <= 0:
                    continue
                present.add(piece)
                ax.barh(y, share, left=left, height=0.72, color=PIECE_COLORS[piece], edgecolor="white",
                        linewidth=1.5, hatch="///" if piece == "other" else None, zorder=3)
                if share >= 0.09:
                    dark = piece not in ("other", "router", "experts", "mlp", "embedding")
                    ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", fontsize=7.5,
                            color="white" if dark else TEXT, zorder=4)
                left += share
            total = totals.loc[run]
            ax.annotate(f"{total:,.0f} µs" if total >= 10 else f"{total:.2f} µs", (1, y), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT_2, annotation_clip=False)
        ax.set_yticks(range(len(runs)), [names.get(run, run) for run in runs])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        _style(ax, WORKLOAD_LABELS.get(workload, workload), "share of the time (total per token at right)")
        ax.grid(False, axis="y")
    handles = [Patch(facecolor=PIECE_COLORS[p], hatch="///" if p == "other" else None, edgecolor="white",
                     label=("dense MLP / experts" if p in ("mlp", "experts") else PIECE_LABELS[p]))
               for p in STACK if p in present and not (p == "mlp" and "experts" in present)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
               labelcolor=TEXT_2, bbox_to_anchor=(0.5, 0.0))
    _headline(fig, headline or f"Where the time goes ({DEVICE_LABELS.get(device, device)})", top=0.9)
    fig.subplots_adjust(bottom=0.75 / (0.42 * len(runs) + 1.9) + 0.05)
    return fig


def _rest(pieces):
    return pieces[["embedding", "layer_norm", "other"]].clip(lower=0).sum(axis=1)


def plot_piece_scaling(table, breakdown, device="mps", workloads=("score", "decode")):
    """How each piece's time per token grows with the width, for the MoE and its two dense matches: attention,
    the feed-forward layer (an MoE's four steps together), the output head, and the rest (embeddings, layer
    norms, other). The panels of a row share their y axis (log scale), so the pieces compare directly."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from moe.dynamics import TEXT_2, _headline, _style
    from moe.results import KIND_COLORS

    kinds = ["dense_full", "moe", "dense_active"]
    trio = in_group(table, "moe_vs_dense")
    sizes = sorted(trio.hidden_size.unique())
    columns = [("attention", lambda p: p.attention), ("feed-forward", lambda p: p[FEED_FORWARD].sum(axis=1)),
               ("output head", lambda p: p.output_head), ("everything else", _rest)]
    fig, axes = plt.subplots(len(workloads), len(columns), figsize=(13, 3.1 * len(workloads)), squeeze=False,
                             sharey="row")
    for r, workload in enumerate(workloads):
        pieces = per_piece(breakdown, device, workload)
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
            _style(ax, name if r == 0 else None, "width h" if r == len(workloads) - 1 else None,
                   f"{'scoring' if workload == 'score' else 'generation'}: µs per token" if c == 0 else None)
        _log_ticks(axes[r][0], "y")
    _headline(fig, f"Each piece's time as the models widen ({DEVICE_LABELS.get(device, device)})",
              sub="Top: scoring (batch 64 x 256 tokens). Bottom: generation (one new token at batch 1). "
                  "Log scales; each row shares its y axis.", top=0.86)
    fig.legend(handles=[Line2D([], [], color=KIND_COLORS[k], marker="o", linewidth=2, label=k) for k in kinds],
               frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="upper right", ncol=3,
               bbox_to_anchor=(0.99, 0.995))
    return fig


def plot_moe_steps(table, breakdown, device="mps", workloads=("score", "decode")):
    """The four MoE steps' time per token (summed over layers) as the number of experts grows (k = 2, top row)
    and as k grows (16 experts, bottom row), next to the pretrained dense model's MLP (dashed)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from moe.dynamics import TEXT_2, _headline, _style

    sweeps = [("experts", "experts", "experts per layer (k = 2)"), ("top_k", "top_k", "k (16 experts per layer)")]
    dense_run = os.path.basename(PT_DENSE)
    fig, axes = plt.subplots(len(sweeps), len(workloads), figsize=(12.5, 3.3 * len(sweeps)), squeeze=False)
    for c, workload in enumerate(workloads):
        pieces = per_piece(breakdown, device, workload)
        dense_mlp = pieces.mlp.get(dense_run, float("nan"))
        for r, (group, column, xlabel) in enumerate(sweeps):
            ax = axes[r][c]
            rows = in_group(table, group).sort_values(column)
            xs = list(rows[column])
            for step in MOE_STEPS:
                ys = pieces.reindex(rows.run)[step].values
                ax.plot(xs, ys, color=PIECE_COLORS[step], marker="o", linewidth=2, markersize=4.5, zorder=3)
            if dense_mlp == dense_mlp:
                ax.axhline(dense_mlp, color=TEXT_2, linestyle="--", linewidth=1, zorder=2)
            ax.set_yscale("log")
            if column == "experts":
                ax.set_xscale("log", base=2)
                ax.set_xticks(xs, [str(x) for x in xs])
                ax.set_xlim(min(xs) * 0.85, max(xs) * 1.18)
            else:
                ax.set_xticks(xs[::2] if len(xs) > 8 else xs)
                ax.set_xlim(min(xs) - 0.5, max(xs) + 0.5)
            _log_ticks(ax, "y")
            _style(ax, WORKLOAD_LABELS.get(workload, workload) if r == 0 else None, xlabel,
                   "µs per token" if c == 0 else None)
    _headline(fig, f"Inside the MoE layer: router, dispatch, experts, combine ({DEVICE_LABELS.get(device, device)})",
              sub="Summed over the 8 layers. Pretrained backbone, h = 64; partitioned experts, so k sets the "
                  "feed-forward work per token and the number of experts sets how many groups are dispatched.",
              top=0.86)
    handles = [Line2D([], [], color=PIECE_COLORS[s], marker="o", linewidth=2, label=PIECE_LABELS[s])
               for s in MOE_STEPS]
    handles.append(Line2D([], [], color=TEXT_2, linestyle="--", linewidth=1, label="pretrained dense model's MLP"))
    fig.subplots_adjust(bottom=0.15)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               labelcolor=TEXT_2, bbox_to_anchor=(0.5, 0.0))
    return fig


def plot_layers(table, breakdown, runs, device="mps", workload="decode"):
    """Time per token of each block (attention, layer norms, feed-forward pieces), one panel per model, with
    each layer's expert count under its bar."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from moe.dynamics import TEXT_2, _headline, _style

    names = dict(zip(table.run, [label(row) for row in table.itertuples()]))
    shapes = dict(zip(table.run, table["shape"]))
    rows = breakdown[(breakdown.device == device) & (breakdown.workload == workload) & (breakdown.layer >= 0)]
    fig, axes = plt.subplots(1, len(runs), figsize=(4.4 * len(runs), 3.6), squeeze=False, sharey=True)
    stack = [p for p in STACK if p not in ("embedding", "output_head", "other")]
    present = set()
    for ax, run in zip(axes[0], runs):
        layers = rows[rows.run == run].pivot_table(index="layer", columns="piece", values="us_per_token",
                                                   aggfunc="sum").reindex(columns=stack).fillna(0)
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
        _style(ax, names.get(run, run), "layer (and its number of experts)",
               "µs per token" if ax is axes[0][0] else None)
        ax.grid(False, axis="x")
    handles = [Patch(facecolor=PIECE_COLORS[p], label="dense MLP / experts" if p in ("mlp", "experts")
                     else PIECE_LABELS[p]) for p in stack if p in present and not (p == "mlp" and "experts" in present)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
               labelcolor=TEXT_2)
    _headline(fig, f"Time per layer ({WORKLOAD_LABELS.get(workload, workload)}, {DEVICE_LABELS.get(device, device)})",
              top=0.85)
    fig.subplots_adjust(bottom=0.27)
    return fig
