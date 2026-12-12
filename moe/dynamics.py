"""How routing develops during training, read from the expert shares that run.py logs to steps.csv.

Every eval_every steps (500 by default) run.py scores the validation split and records, for every MoE
layer, the fraction of routing choices each expert got (its *share*). This module turns those snapshots
into three per-layer measurements over training:

    evenness   how evenly the layer spreads its routing choices, from 0 to 1: 1 = every expert gets the
               same share; 0 = all choices go to just k experts, the most uneven a top-k router can be
               (no expert can get more than 1/k of the choices). It is the shares' entropy H rescaled as
               (H - log k) / (log E - log k), so layers with different k and E compare directly.
    change     total variation distance between consecutive snapshots: the fraction of routing
               choices that moved to a different expert since the previous snapshot (0 to 1).
    settle     the first snapshot after which the shares stay within `tolerance` (total variation)
               of the final shares for the rest of the run.

A layer whose top_k equals its expert count makes no choice (every token uses every expert), so it is
left out (NaN). A layer with top_k = 1 and no router loss gets no gradient (its single weight is always
1), so its routing only drifts with the layers below it: `frozen_router` flags those layers.

Only needs the standard library to compute; the plot_* functions import matplotlib when called.
"""

import csv
import json
import math
import os

NAN = float("nan")
DEAD_SHARE = 0.1  # an expert is "dead" when it gets less than a tenth of an even share (share * E < 0.1)


# ---------------------------------------------------------------------------------------------------
# Loading


def variant(config):
    """How a run was trained, apart from its shape, top_k, balancing and seed.

    "standard" = the whole model trained from the start at the usual learning rate with no router z-loss;
    otherwise a short label: "experts only" (backbone frozen throughout), "staged" (backbone frozen for
    the first freeze_backbone_epochs, with the learning rates if they differ) or "z-loss <strength>".
    """
    if not config.get("train_full_model", True):
        return "experts only"
    if config.get("freeze_backbone_epochs", 0):
        label = "staged"
        if config.get("unfrozen_lr") is not None:
            label += f", lr {config['lr']:g} then {config['unfrozen_lr']:g}"
        return label
    if config.get("router_z_alpha", 0):
        return f"z-loss {config['router_z_alpha']:g}"
    return "standard"


def load_run(run_dir):
    """One run's snapshots and the settings that matter here.

    Returns a dict:
        name, run_dir, config (config.json as a dict)
        experts   (L,) expert count per MoE layer;  top_k (L,) experts per token per layer
        alpha     load_balance_alpha;  seed;  variant (see variant())
        test_loss from results.json (NaN if the run has none)
        steps     (T,) training step of every snapshot
        valid_loss, lr (T,)
        shares    (T, L, E_l) nested lists: shares[t][layer][expert]
    """
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    rows = list(csv.DictReader(open(os.path.join(run_dir, "steps.csv"))))
    results_path = os.path.join(run_dir, "results.json")
    test_loss = NAN
    if os.path.exists(results_path):
        with open(results_path) as f:
            test_loss = json.load(f).get("test_loss", NAN)
    experts = config["num_experts_per_layer"] or []
    top_k = config["top_k"] if isinstance(config["top_k"], list) else [config["top_k"]] * len(experts)
    return {
        "name": os.path.basename(os.path.normpath(run_dir)),
        "run_dir": run_dir,
        "config": config,
        "experts": experts,
        "top_k": top_k,
        "alpha": config["load_balance_alpha"],
        "seed": config["seed"],
        "variant": variant(config),
        "pretrained": config.get("pretrained", False),
        "hidden_size": config.get("hidden_size") or 64,
        "test_loss": test_loss,
        "steps": [int(r["step"]) for r in rows],
        "valid_loss": [float(r["valid_loss"]) for r in rows],
        "lr": [float(r["lr"]) for r in rows],
        "shares": [json.loads(r["expert_shares"]) for r in rows],
    }


def load_runs(runs_root="runs", pretrained=None):
    """Every MoE run under runs_root that has a steps.csv, sorted by name (dense runs are skipped).

    pretrained: True / False keeps only runs that started from the pretrained checkpoint / from scratch
    (None = all). The pretrained sweeps and the from-scratch size study share runs/, and their numbers
    don't compare.
    """
    runs = []
    for name in sorted(os.listdir(runs_root)):
        run_dir = os.path.join(runs_root, name)
        if os.path.exists(os.path.join(run_dir, "steps.csv")):
            run = load_run(run_dir)
            if run["experts"] and (pretrained is None or run["pretrained"] == pretrained):
                runs.append(run)
    return runs


def find(runs, experts=None, top_k=None, alpha=None, seed=None, variant="standard"):
    """Runs matching every given setting. experts/top_k: a list per layer, or one number for every layer.

    variant: "standard" (default) keeps only runs trained the usual way, so frozen-backbone and z-loss
    runs never slip into a comparison of shapes, top_k or balancing; pass a label to pick those, or None
    for every run.
    """
    def per_layer(value, run):
        return value if isinstance(value, list) else [value] * len(run["experts"])

    return [run for run in runs
            if (experts is None or run["experts"] == per_layer(experts, run))
            and (top_k is None or run["top_k"] == per_layer(top_k, run))
            and (alpha is None or run["alpha"] == alpha)
            and (seed is None or run["seed"] == seed)
            and (variant is None or run["variant"] == variant)]


# ---------------------------------------------------------------------------------------------------
# Measurements


def evenness(shares, k=1):
    """How evenly one layer's shares are spread: 1 = perfectly even, 0 = all on k experts (see the module doc)."""
    entropy = -sum(p * math.log(p) for p in shares if p > 0)
    return (entropy - math.log(k)) / (math.log(len(shares)) - math.log(k))


def total_variation(p, q):
    """Fraction of routing choices that differ between two share vectors (0 to 1)."""
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def makes_choice(run, layer):
    """False when every token uses every expert in this layer (top_k == expert count)."""
    return run["top_k"][layer] < run["experts"][layer]


def frozen_router(run, layer):
    """True when this layer's router gets no gradient: top_k = 1 and no router loss."""
    no_router_loss = run["alpha"] == 0 and run["config"].get("router_z_alpha", 0) == 0
    return run["top_k"][layer] == 1 and no_router_loss


def layer_curves(run, layer):
    """evenness (T,) and change (T,) for one layer; change[0] is NaN. All NaN if the layer makes no choice."""
    T = len(run["steps"])
    if not makes_choice(run, layer):
        return [NAN] * T, [NAN] * T
    series = [snapshot[layer] for snapshot in run["shares"]]
    even = [evenness(s, run["top_k"][layer]) for s in series]
    change = [NAN] + [total_variation(a, b) for a, b in zip(series, series[1:])]
    return even, change


def settle_step(run, layer, tolerance=0.05):
    """First step after which the layer's shares stay within `tolerance` of its final shares."""
    if not makes_choice(run, layer):
        return NAN
    series = [snapshot[layer] for snapshot in run["shares"]]
    final = series[-1]
    settled_from = len(series) - 1
    for t in range(len(series) - 1, -1, -1):
        if total_variation(series[t], final) >= tolerance:
            break
        settled_from = t
    return run["steps"][settled_from]


def dead_experts(run, threshold=DEAD_SHARE):
    """Experts whose share falls below threshold / E and stays there.

    Returns a list of dicts: layer, expert, final share * E, and died_at (first step after which it
    stays below the threshold).
    """
    found = []
    for layer, count in enumerate(run["experts"]):
        if not makes_choice(run, layer):
            continue
        for expert in range(count):
            scaled = [snapshot[layer][expert] * count for snapshot in run["shares"]]
            if scaled[-1] >= threshold:
                continue
            died = len(scaled) - 1
            while died > 0 and scaled[died - 1] < threshold:
                died -= 1
            found.append({"layer": layer, "expert": expert, "final_share_x_E": scaled[-1],
                          "died_at": run["steps"][died]})
    return found


def layer_table(run, tolerance=0.05):
    """One row per MoE layer: the settings and the routing summary (list of dicts, ready for pandas)."""
    rows = []
    first_eval = 1 if len(run["steps"]) > 1 else 0
    for layer, (count, k) in enumerate(zip(run["experts"], run["top_k"])):
        even, change = layer_curves(run, layer)
        rows.append({
            "run": run["name"], "seed": run["seed"], "alpha": run["alpha"], "variant": run["variant"],
            "layer": layer, "experts": count, "top_k": k,
            "makes_choice": makes_choice(run, layer), "frozen_router": frozen_router(run, layer),
            "evenness_start": even[0], "evenness_end": even[-1],
            "evenness_min": min((e for e in even if e == e), default=NAN),
            "first_change": change[first_eval],   # how much moved in the first eval_every steps
            "settle_step": settle_step(run, layer, tolerance),
            "dead_experts": sum(1 for d in dead_experts(run) if d["layer"] == layer),
        })
    return rows


def summary_table(runs, tolerance=0.05):
    """layer_table for every run, concatenated."""
    return [row for run in runs for row in layer_table(run, tolerance)]


def run_table(runs):
    """One row per run: settings, test loss and its routing in brief (list of dicts, ready for pandas).

    Evenness columns average the layers that make a choice and have a router that learns; "late" is
    layers 5-7. dip = how far late-layer evenness falls from step 0 to its lowest point.
    """
    rows = []
    for run in runs:
        learned = [layer for layer in range(len(run["experts"]))
                   if makes_choice(run, layer) and not frozen_router(run, layer)]
        late = [layer for layer in learned if layer >= 5]
        late_curve = mean_curve([layer_curves(run, layer)[0] for layer in late]) if late else []
        rows.append({
            "run": run["name"], "shape": shape_label(run), "alpha": run["alpha"], "variant": run["variant"],
            "seed": run["seed"], "test_loss": run["test_loss"],
            "evenness_end": _mean([layer_curves(run, layer)[0][-1] for layer in learned]),
            "late_evenness_end": late_curve[-1] if late else NAN,
            "late_dip": late_curve[0] - min(late_curve) if late else NAN,
            "dead_experts": sum(1 for d in dead_experts(run) if not frozen_router(run, d["layer"])),
        })
    return rows


def _mean(values):
    """Mean ignoring NaN (NaN if nothing is left)."""
    kept = [v for v in values if v == v]
    return sum(kept) / len(kept) if kept else NAN


def mean_curve(curves):
    """Point-wise mean of equally long lists, ignoring NaN (NaN where every value is NaN)."""
    out = []
    for values in zip(*curves):
        kept = [v for v in values if v == v]
        out.append(sum(kept) / len(kept) if kept else NAN)
    return out


def shape_label(run):
    """Short label: expert counts and top_k per layer, e.g. '2-4-4-6-6-8-8-10 k2'."""
    k = run["top_k"]
    k_label = str(k[0]) if len(set(k)) == 1 else "-".join(map(str, k))
    return "-".join(map(str, run["experts"])) + " k" + k_label


# ---------------------------------------------------------------------------------------------------
# Plots (matplotlib, imported when called)

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
# Ordinal blue ramp (light -> dark) for ordered things such as layer 0 -> 7 or alpha low -> high.
# Evenly spaced in OKLab lightness so neighbouring layers stay distinguishable (checked with the dataviz
# palette validator, --ordinal).
BLUE_RAMP = ["#84b9f3", "#71a4de", "#5f8fc9", "#4d7bb5", "#3c67a0", "#2b548d", "#1b4179", "#0a2f66"]
# Identity (unordered groups), in this fixed order; at most four per chart. Checked with the dataviz palette
# validator: passes, with a contrast warning, so every chart using it also names its lines directly.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MUTED = "#b3b3b3"


def ramp(n):
    """n colors from the ordinal blue ramp, spread over its whole range."""
    if n == 1:
        return [BLUE_RAMP[-1]]
    return [BLUE_RAMP[round(i * (len(BLUE_RAMP) - 1) / (n - 1))] for i in range(n)]


def _style(ax, title=None, xlabel=None, ylabel=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT_2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT_2)


def _thousands(ax, axis="x"):
    from matplotlib.ticker import FuncFormatter
    getattr(ax, axis + "axis").set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))


def _label_ends(ax, x, ys, labels, colors=None, min_gap=None):
    """Name each line at its right end, nudging labels apart so they don't overlap."""
    ends = sorted(((y[-1], label) for y, label in zip(ys, labels) if y[-1] == y[-1]))
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = min_gap if min_gap is not None else (hi - lo) * 0.045
    placed = []
    for y, label in ends:
        if placed and y - placed[-1][0] < gap:
            y = placed[-1][0] + gap
        placed.append((y, label))
    for y, label in placed:
        ax.annotate(label, (x[-1], y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT_2, annotation_clip=False)


def plot_layer_curves(runs, title=None, tolerance=0.05, warmup_step=None):
    """Two panels for one setting (averaged over its seeds): evenness and change per layer over training."""
    import matplotlib.pyplot as plt

    run = runs[0]
    steps = run["steps"]
    layers = [layer for layer in range(len(run["experts"])) if makes_choice(run, layer)]
    colors = dict(zip(layers, ramp(len(layers))))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    evens, changes = [], []
    for layer in layers:
        curves = [layer_curves(r, layer) for r in runs]
        even = mean_curve([c[0] for c in curves])
        change = mean_curve([c[1] for c in curves])
        evens.append(even)
        changes.append(change)
        left.plot(steps, even, color=colors[layer], linewidth=2)
        right.plot(steps[1:], change[1:], color=colors[layer], linewidth=2)
    seeds = f" (mean of {len(runs)} seeds)" if len(runs) > 1 else ""
    _style(left, "Routing evenness by layer" + seeds, "training step", "evenness (1 = all experts used equally)")
    _style(right, "Routing change between snapshots (colors as left)", "training step",
           f"share of routing that moved (per {steps[1] - steps[0]} steps)")
    right.set_yscale("log")
    for ax in (left, right):
        _thousands(ax)
        if warmup_step:
            ax.axvline(warmup_step, color=MUTED, linewidth=1)
            ax.annotate("end of warmup", (warmup_step, 1), xycoords=("data", "axes fraction"),
                        xytext=(4, -10), textcoords="offset points", fontsize=8, color=TEXT_2)
    labels = [f"layer {layer}" for layer in layers]
    _label_ends(left, steps, evens, labels)
    left.set_xlim(steps[0], steps[-1] * 1.12)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    return fig


def plot_settle_by_layer(groups, tolerance=0.05):
    """Settle step per layer: one line per group (label -> runs), seeds as dots, mean as the line."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = CATEGORICAL if len(groups) > 1 else [BLUE_RAMP[-2]]
    for (label, runs), color in zip(groups.items(), colors):
        layers = range(len(runs[0]["experts"]))
        per_seed = [[settle_step(r, layer, tolerance) for layer in layers] for r in runs]
        for values in per_seed:
            ax.scatter(list(layers), values, s=22, color=color, alpha=0.45, linewidths=0)
        ax.plot(list(layers), mean_curve(per_seed), color=color, linewidth=2, marker="o", markersize=5,
                label=f"{label} ({len(runs)} seed{'s' if len(runs) > 1 else ''})")
    _style(ax, f"Step after which each layer's routing stays within {tolerance:.0%} of its final split",
           "layer (0 = closest to the input)", "settle step")
    ax.set_xticks(list(range(len(next(iter(groups.values()))[0]["experts"]))))
    _thousands(ax, "y")
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2)
    fig.tight_layout()
    return fig


def plot_evenness_map(runs, title, value="evenness_end", tolerance=0.05):
    """Heatmap: one row per run, one column per layer, colored by final evenness (or settle step).

    Each cell is labelled with the layer's expert count and top_k. Layers that make no choice are gray.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    rows = [layer_table(run, tolerance) for run in runs]
    L = max(len(r) for r in rows)
    values = [[row[layer][value] if layer < len(row) else NAN for layer in range(L)] for row in rows]
    finite = [v for line in values for v in line if v == v]
    # Sequential blue: darker = more uneven routing (low evenness) or later settling.
    cmap = LinearSegmentedColormap.from_list("blue", ["#eaf3fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    if value == "evenness_end":
        cmap = cmap.reversed()
    cmap.set_bad("#f2f2f2")
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(runs) + 1.6))
    image = ax.imshow([[v if v == v else NAN for v in line] for line in values], aspect="auto", cmap=cmap,
                      vmin=min(finite), vmax=max(finite))
    for i, row in enumerate(rows):
        for layer, cell in enumerate(row):
            note = f"{cell['experts']}e k{cell['top_k']}"
            if not cell["makes_choice"]:
                note += "\nno choice"
            elif cell["frozen_router"]:
                note += "\nfrozen"
            v = values[i][layer]
            dark = v == v and (v - min(finite)) / ((max(finite) - min(finite)) or 1) > 0.55
            if value == "evenness_end":
                dark = v == v and (max(finite) - v) / ((max(finite) - min(finite)) or 1) > 0.55
            ax.text(layer, i, note, ha="center", va="center", fontsize=7,
                    color="#ffffff" if dark else TEXT)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([shape_label(r) + (f"  α={r['alpha']:g}" if r["alpha"] else "")
                        + (f"  ({r['variant']})" if r["variant"] != "standard" else "") for r in runs],
                       fontsize=8, color=TEXT_2)
    ax.set_xticks(range(L))
    ax.set_xticklabels([f"layer {i}" for i in range(L)], fontsize=8, color=TEXT_2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=TEXT_2, length=0)
    bar.set_label("final evenness (1 = even)" if value == "evenness_end" else value.replace("_", " "),
                  fontsize=8, color=TEXT_2)
    fig.tight_layout()
    return fig


def plot_groups_over_time(groups, layers=None, title=None, warmup_step=None, measure="evenness",
                          categorical=False):
    """One line per group over training (seeds averaged): mean evenness over `layers` (default every layer
    that makes a choice), or measure="valid_loss".

    groups: label -> list of runs. Ordered groups (e.g. alpha low -> high) get the ordinal blue ramp (at
    most 8); categorical=True gives unordered groups the categorical colors instead (at most 4).
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colors = CATEGORICAL[:len(groups)] if categorical else ramp(len(groups))
    curves, labels = [], []
    for (label, runs), color in zip(groups.items(), colors):
        if measure == "valid_loss":
            steps = runs[0]["steps"][1:]                   # step 0 (untrained) would flatten the plot
            curve = mean_curve([r["valid_loss"][1:] for r in runs])
        else:
            steps = runs[0]["steps"]
            chosen = layers if layers is not None else range(len(runs[0]["experts"]))
            curve = mean_curve([mean_curve([layer_curves(r, layer)[0] for layer in chosen]) for r in runs])
        ax.plot(steps, curve, color=color, linewidth=2)
        curves.append(curve)
        labels.append(label)
    which = "all layers" if layers is None else "layers " + ", ".join(map(str, layers))
    if measure == "valid_loss":
        _style(ax, title or "Validation loss over training", "training step", "validation loss")
    else:
        _style(ax, title or f"Routing evenness over training ({which})", "training step",
               "mean evenness (1 = even)")
    _thousands(ax)
    if warmup_step:
        ax.axvline(warmup_step, color=MUTED, linewidth=1)
    ax.set_xlim(steps[0] if measure == "valid_loss" else 0, steps[-1] * 1.3)
    ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= steps[-1]])   # no ticks in the label margin
    _label_ends(ax, steps, curves, labels)
    fig.tight_layout()
    return fig


def plot_layers_by_seed(groups, value="evenness_end", columns=4):
    """Small multiples, one panel per group (label -> runs): a layer-by-layer value (default final evenness),
    one line per seed, so you can see whether a pattern repeats across seeds. Same y-axis in every panel."""
    import matplotlib.pyplot as plt

    rows_needed = math.ceil(len(groups) / columns)
    fig, axes = plt.subplots(rows_needed, columns, figsize=(3 * columns, 2.5 * rows_needed + 0.4),
                             sharex=True, sharey=True, squeeze=False)
    seeds = sorted({r["seed"] for runs in groups.values() for r in runs})
    color = dict(zip(seeds, CATEGORICAL))
    for ax, (label, runs) in zip(axes.flat, groups.items()):
        for run in sorted(runs, key=lambda r: r["seed"]):
            table = layer_table(run)
            ax.plot([row["layer"] for row in table],
                    [row[value] if row["makes_choice"] and not row["frozen_router"] else NAN for row in table],
                    color=color[run["seed"]], linewidth=1.6, marker="o", markersize=3.5, label=f"seed {run['seed']}")
        _style(ax, label)
        ax.title.set_fontsize(9)
        ax.set_xticks(range(len(runs[0]["experts"])))
    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("layer", fontsize=9, color=TEXT_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("final evenness" if value == "evenness_end" else value.replace("_", " "),
                      fontsize=9, color=TEXT_2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(seeds), frameon=False, fontsize=8,
               labelcolor=TEXT_2)
    fig.suptitle("Gaps in a line: that layer makes no choice", x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_test_loss(rows, reference=None, title="Test loss by shape"):
    """Dot plot. rows: label -> {series label -> runs}; each run is a dot, each series' mean a short bar.
    Series are colored in the categorical order (at most 4). reference: {label: loss} drawn as gray lines.
    Rows are drawn top to bottom in the order given."""
    import matplotlib.pyplot as plt

    series = list(dict.fromkeys(name for row in rows.values() for name in row))
    color = dict(zip(series, CATEGORICAL))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.5))
    offset = {name: (i - (len(series) - 1) / 2) * 0.22 for i, name in enumerate(series)}
    for y, (label, row) in enumerate(rows.items()):
        for name, runs in row.items():
            losses = [r["test_loss"] for r in runs]
            yy = y + offset[name]
            ax.scatter(losses, [yy] * len(losses), s=26, color=color[name], alpha=0.8, linewidths=0, zorder=3)
            if len(losses) > 1:
                mean = sum(losses) / len(losses)
                ax.plot([mean, mean], [yy - 0.09, yy + 0.09], color=color[name], linewidth=2.5, zorder=4)
    for label, value in (reference or {}).items():
        ax.axvline(value, color=MUTED, linewidth=1, zorder=1)
        ax.annotate(label, (value, 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                    textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(rows), fontsize=8, color=TEXT_2)
    ax.invert_yaxis()
    _style(ax, title, "test loss (lower is better)")
    ax.grid(False, axis="y")
    for name in series:
        ax.scatter([], [], s=26, color=color[name], label=name)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower right")
    fig.tight_layout()
    return fig


def plot_change_and_loss(runs, warmup_step=None):
    """Validation loss and mean routing change over training, as two stacked panels on one step axis."""
    import matplotlib.pyplot as plt

    steps = runs[0]["steps"]
    layers = [layer for layer in range(len(runs[0]["experts"])) if makes_choice(runs[0], layer)]
    loss = mean_curve([r["valid_loss"] for r in runs])
    change = mean_curve([mean_curve([layer_curves(r, layer)[1] for layer in layers]) for r in runs])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True)
    top.plot(steps[1:], loss[1:], color=BLUE_RAMP[-2], linewidth=2)
    bottom.plot(steps[1:], change[1:], color=BLUE_RAMP[-2], linewidth=2)
    bottom.set_yscale("log")
    _style(top, "Validation loss", None, "loss")
    _style(bottom, "Mean routing change between snapshots (all layers)", "training step", "share moved")
    _thousands(bottom)
    for ax in (top, bottom):
        if warmup_step:
            ax.axvline(warmup_step, color=MUTED, linewidth=1)
    top.annotate(f"step 0 left out (loss {loss[0]:.1f} before training)", (1, 1), xycoords="axes fraction",
                 ha="right", va="bottom", fontsize=8, color=TEXT_2)
    fig.tight_layout()
    return fig


def plot_position_profile(runs, tolerance=0.05):
    """Three panels across every run: per layer position, how much routing moved in the first snapshot
    interval, the settle step and the final evenness. Dots = one run's layer; line = mean over runs.

    Layers that make no choice and frozen routers are left out.
    """
    import matplotlib.pyplot as plt

    rows = [row for row in summary_table(runs, tolerance) if row["makes_choice"] and not row["frozen_router"]]
    L = max(row["layer"] for row in rows) + 1
    interval = runs[0]["steps"][1] - runs[0]["steps"][0]
    panels = (("first_change", f"Routing moved in the first {interval} steps", "share of routing moved"),
              ("settle_step", f"Settle step (within {tolerance:.0%} of final)", "step"),
              ("evenness_end", "Final evenness", "evenness (1 = even)"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (key, title, ylabel) in zip(axes, panels):
        means = []
        for layer in range(L):
            values = [row[key] for row in rows if row["layer"] == layer and row[key] == row[key]]
            # Spread the dots a little sideways so overlapping runs stay visible.
            offsets = [(i - (len(values) - 1) / 2) * min(0.5 / max(len(values), 1), 0.03) for i in range(len(values))]
            ax.scatter([layer + o for o in offsets], values, s=10, color=BLUE_RAMP[1], alpha=0.5, linewidths=0)
            means.append(sum(values) / len(values) if values else NAN)
        ax.plot(range(L), means, color=BLUE_RAMP[-1], linewidth=2, marker="o", markersize=5)
        _style(ax, title, "layer (0 = closest to the input)", ylabel)
        ax.set_xticks(range(L))
        if key == "settle_step":
            _thousands(ax, "y")
    fig.suptitle(f"Every MoE run ({len(runs)}): dots are single runs, the line is the mean",
                 x=0.01, ha="left", fontsize=10, color=TEXT_2)
    fig.tight_layout()
    return fig
