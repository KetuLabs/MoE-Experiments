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


def setting_of(run_name):
    """A run's name without its seed, so runs of the same setting (in one folder or across folders) match."""
    import re

    return re.sub(r"_s\d+$", "", run_name)


def matched_settings(*per_runs):
    """The settings (setting_of) that appear in every given run_table DataFrame."""
    sets = [set(table.run.map(setting_of)) for table in per_runs]
    return set.intersection(*sets)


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


# The three models keep the colors of the architecture figures (figures/moe_vs_dense_models.svg): blue for
# the full dense layer, orange for the MoE, green for the narrow dense layer. Checked with the dataviz palette
# validator (all pairs, color-blind safe); every chart also names its lines directly.
DENSE_FULL, MOE, DENSE_ACTIVE = "#3b6ea8", "#c2571a", "#2a9d6f"
# Ordinal orange ramp (light -> dark) for ordered MoE settings such as width; passes the validator's --ordinal.
ORANGE_RAMP = ["#f5a06b", "#ec8547", "#d96a2b", "#c2571a", "#a3460f", "#7a330a"]


def _ordinal(n):
    """n colors spread over the orange ramp (light -> dark), for ordered MoE settings."""
    if n == 1:
        return [ORANGE_RAMP[-1]]
    return [ORANGE_RAMP[round(i * (len(ORANGE_RAMP) - 1) / (n - 1))] for i in range(n)]


def _headline(fig, text, top=0.86, sub=None, tight=True):
    """The figure's finding, as a sentence above its panels (the panel titles say what is plotted), with an
    optional grey line under it on how to read the figure. tight=False leaves the panel layout to the caller
    (for figures tight_layout can't handle, which call fig.subplots_adjust themselves)."""
    if tight:
        fig.tight_layout(rect=(0, 0, 1, top))
    if sub is None:
        fig.suptitle(text, x=0.01, y=top + (1 - top) * 0.6, ha="left", va="center", fontsize=12.5,
                     fontweight="bold", color=TEXT)
        return
    fig.suptitle(text, x=0.01, y=top + (1 - top) * 0.75, ha="left", va="center", fontsize=12.5,
                 fontweight="bold", color=TEXT)
    fig.text(0.01, top + (1 - top) * 0.3, sub, ha="left", va="center", fontsize=9.5, color=TEXT_2)


def _percent(axis):
    import matplotlib.pyplot as plt
    axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


def _name_ends(ax, ends, min_gap=None):
    """Label lines at their own right ends (which may differ), nudging labels apart vertically."""
    lo, hi = ax.get_ylim()
    gap = min_gap if min_gap is not None else (hi - lo) * 0.05
    placed = []
    for x, y, text, color in sorted(ends, key=lambda e: e[1]):
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    color=TEXT_2, annotation_clip=False)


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


# Heatmaps. Magnitude: one blue hue, pale -> dark (the AnalyzeExperts lift colors). Change: blue = lower
# (better for a loss), warm grey = no change, red = higher; the poles keep their meaning in every notebook.
BLUES = ["#f7f7f5", "#9ec5f4", "#2a78d6", "#0d366b"]
DIVERGING = ["#2a78d6", "#f0efec", "#e34948"]


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def heatmap(ax, values, fmt="{:.2f}", vmin=None, vmax=None, center=None, rows=None, columns=None,
            title=None, xlabel=None, ylabel=None, fontsize=8, reverse=False, flip=False):
    """An annotated heatmap of a 2-D array or DataFrame, every cell labelled with its value.

    Sequential blue (pale = low) unless `center` is given, then diverging around it (blue below, red above).
    reverse=True darkens low values instead (e.g. a loss, where low is good); flip=True swaps the diverging poles
    (red below, blue above, e.g. for an accuracy). NaN cells stay blank with a dash.
    rows / columns: tick labels (default: the DataFrame's index / columns). Returns the image, for a colorbar.
    """
    import numpy as np

    data = np.asarray(values, dtype=float)
    rows = list(values.index) if rows is None and hasattr(values, "index") else rows
    columns = list(values.columns) if columns is None and hasattr(values, "columns") else columns
    finite = data[np.isfinite(data)]
    if center is None:
        lo = finite.min() if vmin is None else vmin
        hi = finite.max() if vmax is None else vmax
        cmap = _cmap(BLUES[::-1] if reverse else BLUES, "blues")
    else:
        reach = np.abs(finite - center).max() if vmax is None else vmax - center
        lo, hi = center - reach, center + reach
        cmap = _cmap(DIVERGING[::-1] if flip else DIVERGING, "change")
    cmap.set_bad("#fbfbfa")
    image = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=lo, vmax=hi, aspect="auto",
                      interpolation="nearest")
    span = (hi - lo) or 1
    for (r, c), value in np.ndenumerate(data):
        if not np.isfinite(value):
            ax.text(c, r, "–", ha="center", va="center", fontsize=fontsize, color="#bbbbbb")
            continue
        level = (value - lo) / span
        dark = (level < 0.25 if reverse else level > 0.62) if center is None else abs(level - 0.5) > 0.36
        ax.text(c, r, fmt(value) if callable(fmt) else fmt.format(value), ha="center", va="center", fontsize=fontsize,
                color="white" if dark else TEXT)
    ax.set_xticks(range(data.shape[1]), columns if columns is not None else range(data.shape[1]))
    ax.set_yticks(range(data.shape[0]), rows if rows is not None else range(data.shape[0]))
    ax.set_xticks(np.arange(data.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, colors=TEXT_2, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT_2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT_2)
    return image


def _colorbar(fig, image, ax, label, fmt=None, pad=0.02):
    bar = fig.colorbar(image, ax=ax, shrink=0.8, pad=pad, aspect=25)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=TEXT_2, length=0)
    bar.set_label(label, fontsize=8.5, color=TEXT_2)
    if fmt == "percent":
        _percent(bar.ax.yaxis)
    return bar


# ---------------------------------------------------------------------------------------------------
# Figures for notebooks/03.ExpertDynamics.ipynb: each states its finding in its headline.


def _group_curve(runs, layers):
    """Mean evenness over training across `layers` (those that make a choice) and across runs."""
    curves = [layer_curves(run, layer)[0] for run in runs for layer in layers if makes_choice(run, layer)]
    return mean_curve(curves)


def _steps_axis(ax):
    _thousands(ax)
    ax.set_xlim(left=0)


def plot_lifecycle(baseline, table, warmup_step, settle_by=6000):
    """Three panels. Left: the baseline's evenness over training, early (0-4) and late (5-7) layers, with the
    three phases shaded. Middle: the share of all layers (every run) whose routing has settled, by step.
    Right: the baseline's validation loss, which keeps falling after the routing has settled."""
    import matplotlib.pyplot as plt
    import numpy as np

    steps = baseline[0]["steps"]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14.5, 4), gridspec_kw={"width_ratios": [1.8, 1, 1]})
    early, late = _group_curve(baseline, range(5)), _group_curve(baseline, range(5, 8))
    lowest = int(np.nanargmin(late))
    recovered = settle_by
    for ax in (left, right):
        ax.axvspan(0, steps[lowest], color=GRID, alpha=0.9, linewidth=0, zorder=0)
        ax.axvspan(steps[lowest], recovered, color=GRID, alpha=0.4, linewidth=0, zorder=0)
    left.plot(steps, early, color=ORANGE_RAMP[0], linewidth=2, zorder=3)
    left.plot(steps, late, color=ORANGE_RAMP[-1], linewidth=2, zorder=3)
    left.set_ylim(0, 1.1)
    for x, text in ((steps[lowest] / 2, "collapse"), ((steps[lowest] + recovered) / 2, "recovery"),
                    ((recovered + steps[-1]) / 2, "locked in")):
        left.annotate(text, (x, 1.02), ha="center", va="bottom", fontsize=7.5, color=TEXT_2, style="italic")
    _steps_axis(left)
    left.set_xlim(0, steps[-1] * 1.18)
    _style(left, "Evenness, 8 experts, k = 2, no balancing", "training step",
           "evenness (1 = every expert equally used)")
    _label_ends(left, steps, [early, late], ["layers 0-4", "layers 5-7"], min_gap=0.06)

    kept = table[table.makes_choice]
    grid = np.arange(0, steps[-1] + 1, steps[1] - steps[0])
    settled = [(kept.settle_step <= s).mean() for s in grid]
    middle.plot(grid, settled, color=MOE, linewidth=2, zorder=3)
    share = (kept.settle_step <= settle_by).mean()
    middle.scatter([settle_by], [share], s=40, color=MOE, zorder=4)
    middle.annotate(f"{share:.0%} by step {settle_by:,}", (settle_by, share), xytext=(8, -14),
                    textcoords="offset points", fontsize=8.5, color=TEXT, fontweight="bold")
    middle.set_ylim(0, 1.05)
    _percent(middle.yaxis)
    _steps_axis(middle)
    _style(middle, f"Layers settled (all {len(kept)} layers)", "training step",
           "share of layers")

    loss = mean_curve([run["valid_loss"] for run in baseline])
    right.plot(steps[1:], loss[1:], color=TEXT_2, linewidth=2, zorder=3)
    _steps_axis(right)
    _style(right, "Validation loss, same runs as left", "training step", "validation loss")
    _headline(fig, "Routing collapses during warmup, partly recovers, and locks in early while the loss keeps falling",
              sub="Shaded: the collapse (to the late layers' lowest point) and the recovery (until most layers "
                  f"have settled). Warmup ends at step {warmup_step:,.0f}.", top=0.83)
    return fig


def plot_depth(table):
    """Final evenness by layer position, one line per expert count in the layer (k = 2 layers only)."""
    import matplotlib.pyplot as plt

    k2 = table[table.makes_choice & (table.top_k == 2)]
    means = k2.pivot_table(index="experts", columns="layer", values="evenness_end", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    colors = _ordinal(len(means))
    ends = []
    for (count, row), color in zip(means.iterrows(), colors):
        ax.plot(row.index, row.values, color=color, linewidth=2, marker="o", markersize=5, zorder=3)
        ends.append((row.index[-1], row.values[-1], f"{count} experts", color))
    ax.set_xticks(range(8), [f"layer {i}" for i in range(8)])
    ax.set_xlim(-0.3, 7.9)
    ax.set_ylim(0, 1.05)
    _style(ax, None, "layer (0 = nearest the input)", "final evenness (1 = every expert equally used)")
    _name_ends(ax, ends, min_gap=0.06)
    _headline(fig, "Deeper layers route less evenly, and 8-expert layers less evenly than 4-expert ones",
              sub="k = 2 layers from the uniform and mixed 4/8 layouts, no balancing; each point averages every "
                  "layer of that size at that depth.", top=0.83)
    return fig


def plot_topk_evenness(table):
    """Final evenness against k, one line per expert count (uniform layouts, no balancing)."""
    import matplotlib.pyplot as plt

    means = table[table.makes_choice].groupby(["experts", "top_k"]).evenness_end.mean()
    counts = sorted(means.index.get_level_values(0).unique())
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    ends = []
    for count, color in zip(counts, _ordinal(len(counts))):
        row = means[count]
        ax.plot(row.index, row.values, color=color, linewidth=2, marker="o", markersize=5, zorder=3)
        ends.append((row.index[-1], row.values[-1], f"E = {count}", color))
    ax.set_ylim(0.5, 1.02)
    ax.set_xlim(1.5, means.index.get_level_values(1).max() + 1.8)
    _style(ax, None, "experts each token uses (k)", "final evenness (mean over layers)")
    _name_ends(ax, ends, min_gap=0.03)
    _headline(fig, "Using more experts per token spreads the routing; having more experts concentrates it",
              sub="Uniform layouts without balancing; a layer that uses every expert (k = E) makes no choice and "
                  "is left out.", top=0.83)
    return fig


def plot_balancing_over_time(groups, layers=range(5, 8)):
    """Evenness of the late layers over training, one line per balancing strength."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    names = list(groups)
    colors = _ordinal(len(names))
    curves, steps = [], None
    for name, color in zip(names, colors):
        steps = groups[name][0]["steps"]
        curve = _group_curve(groups[name], layers)
        ax.plot(steps, curve, color=color, linewidth=2, zorder=3)
        curves.append(curve)
    ax.set_ylim(0, 1.05)
    _steps_axis(ax)
    ax.set_xlim(0, steps[-1] * 1.15)
    _style(ax, None, "training step", "evenness of layers 5-7")
    _label_ends(ax, steps, curves, names, min_gap=0.055)
    _headline(fig, "From α = 0.01 balancing lets the late layers recover; from α = 0.1 they never collapse",
              sub="8 experts, k = 2, mean of layers 5-7 and of every seed at each strength.", top=0.83)
    return fig


def plot_dead(dead):
    """Left: when experts die (step after which they stay dead). Right: which layers they are in, for runs with
    up to 16 experts per layer, without and with balancing."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.9))
    bins = np.arange(0, dead.died_at.max() + 1001, 1000)
    left.hist(dead.died_at, bins=bins, color=MOE, rwidth=0.85, zorder=3)
    early = (dead.died_at <= 1000).mean()
    left.annotate(f"{early:.0%} are dead by step 1,000", (1000, left.get_ylim()[1] * 0.92), xytext=(10, 0),
                  textcoords="offset points", fontsize=8.5, color=TEXT, fontweight="bold", va="top")
    _thousands(left)
    _style(left, f"When they die ({len(dead)} dead experts)", "training step after which the expert stays dead",
           "dead experts")
    left.grid(False, axis="x")
    small = dead[dead.experts <= 16]
    layers = range(8)
    bottom = np.zeros(8)
    for balanced, color, label in ((False, MOE, "no balancing"), (True, MUTED, "with balancing")):
        counts = small[(small.alpha > 0) == balanced].groupby("layer").size().reindex(layers, fill_value=0)
        right.bar(layers, counts, bottom=bottom, color=color, width=0.7, label=label, zorder=3)
        bottom += counts.values
    right.set_xticks(layers, [str(i) for i in layers])
    right.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper left")
    big = (dead.experts > 16).sum()
    right.set_ylim(0, bottom.max() * 1.15)
    _style(right, "Which layer (runs with up to 16 experts per layer)", "layer (0 = nearest the input)",
           "dead experts")
    right.grid(False, axis="x")
    _headline(fig, "Experts die early in training, and almost only without balancing",
              sub="Dead: under a tenth of an even share of its layer's tokens until the end of training. "
                  f"The {big} dead experts of the 32-expert runs are spread over every layer.", top=0.83)
    return fig


def plot_full_vs_partitioned(full, partitioned, full_table, part_table):
    """Left: late-layer evenness over training for the 8 x k2 baseline with full-width and partitioned experts.
    Right: final evenness by layer for every k = 2 layer without balancing in each set of runs."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.9))
    labels = ("full-width experts", "partitioned experts")
    colors = (TEXT_2, MOE)
    curves = []
    for runs, color in zip((full, partitioned), colors):
        curve = _group_curve(runs, range(5, 8))
        left.plot(runs[0]["steps"], curve, color=color, linewidth=2, zorder=3)
        curves.append(curve)
    steps = partitioned[0]["steps"]
    left.set_ylim(0, 1.05)
    _steps_axis(left)
    left.set_xlim(0, steps[-1] * 1.3)
    left.set_xticks([0, 5000, 10000, 15000, 20000, 25000])
    _style(left, "Evenness of layers 5-7 (8 experts, k = 2, no balancing)", "training step", "evenness")
    _label_ends(left, steps, curves, labels, min_gap=0.06)
    ends = []
    for t, color, label in zip((full_table, part_table), colors, labels):
        kept = t[t.makes_choice & ~t.frozen_router & (t.top_k == 2) & (t.alpha == 0)]
        means = kept.groupby("layer").evenness_end.mean()
        right.plot(means.index, means.values, color=color, linewidth=2, marker="o", markersize=5, zorder=3)
        ends.append((means.index[-1], means.values[-1], label, color))
    right.set_xticks(range(8))
    right.set_xlim(-0.3, 9.3)
    right.set_ylim(0, 1.05)
    _style(right, "Final evenness by layer (every k = 2 layer, no balancing)", "layer (0 = nearest the input)")
    _name_ends(right, ends, min_gap=0.06)
    _headline(fig, "Partitioned experts go through the same phases as full-width ones but route less evenly",
              sub="Full-width: every expert as wide as the whole feed-forward (runs_v2_full_width_experts). "
                  "Partitioned: the experts split it.", top=0.83)
    return fig


# ---------------------------------------------------------------------------------------------------
# A closer look (notebooks/03.ExpertDynamics.ipynb): heatmaps and the numbers behind the figures above.


def plot_share_maps(settings, layers=(0, 3, 5, 7), vmax=3):
    """Every expert's share over training, as heatmaps: one row of panels per layer, one column per setting.

    settings: {label: run}. In each panel a row is an expert (busiest at the end on top), a column a snapshot;
    the color is share x E, so 1 = an even share and 0 = unused (k = 2 caps it at E / 2)."""
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(settings)
    fig, axes = plt.subplots(len(layers), len(names), figsize=(5.6 * len(names), 1.25 * len(layers) + 1.6),
                             squeeze=False, sharex=True)
    for col, name in enumerate(names):
        run = settings[name]
        steps = run["steps"]
        for row, layer in enumerate(layers):
            ax = axes[row, col]
            count = run["experts"][layer]
            data = np.array([snapshot[layer] for snapshot in run["shares"]]).T * count  # (E, T)
            data = data[np.argsort(-data[:, -1])]
            image = ax.imshow(data, cmap=_cmap(BLUES, "blues"), vmin=0, vmax=vmax, aspect="auto",
                              interpolation="nearest", extent=(steps[0], steps[-1], count - 0.5, -0.5))
            ax.set_yticks([0, count - 1], ["busiest", "least used"])
            ax.tick_params(length=0, labelsize=8, colors=TEXT_2)
            for spine in ax.spines.values():
                spine.set_visible(False)
            dead = int((data[:, -1] < DEAD_SHARE).sum())
            note = f"   {dead} dead" if dead else ""
            ax.set_title(f"layer {layer}: evenness {layer_curves(run, layer)[0][-1]:.2f} at the end{note}",
                         loc="left", fontsize=9, color=TEXT_2)
            if row == 0:
                ax.annotate(name, (0, 1), xycoords="axes fraction", xytext=(0, 22), textcoords="offset points",
                            fontsize=11, color=TEXT, fontweight="bold")
        _thousands(axes[-1, col])
        axes[-1, col].set_xlabel("training step", fontsize=9, color=TEXT_2)
    _headline(fig, "Without balancing, a few experts take over the deeper layers within 500 steps and keep them; "
                   "with α = 0.01 the shares even out again",
              sub="Each panel: one layer's experts (rows, busiest at the end on top) over training. Color: share × E, "
                  "so 1 is an even share and white is unused. 8 experts, k = 2, seed 0.", top=0.88)
    _colorbar(fig, image, axes, "share × E (1 = even share)")
    return fig


def plot_layer_profile(table):
    """Three bar panels by layer, over every run's layers that make a choice: how much routing moved in the
    first 500 steps, the median settle step, and the mean final evenness."""
    import matplotlib.pyplot as plt

    kept = table[table.makes_choice & ~table.frozen_router]
    by_layer = kept.groupby("layer").agg(first_change=("first_change", "mean"), settle=("settle_step", "median"),
                                         evenness=("evenness_end", "mean"))
    layers = list(by_layer.index)
    colors = _ordinal(len(layers))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = (("first_change", "Routing that moved in the first 500 steps", "{:.0%}"),
              ("settle", "Median step at which routing settles", "{:,.0f}"),
              ("evenness", "Mean final evenness", "{:.2f}"))
    for ax, (column, title, fmt) in zip(axes, panels):
        values = by_layer[column]
        ax.bar(layers, values, color=colors, width=0.7, zorder=3)
        for x, v in zip(layers, values):
            ax.annotate(fmt.format(v), (x, v), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=7.5, color=TEXT_2)
        ax.set_xticks(layers)
        ax.set_ylim(0, values.max() * 1.18)
        _style(ax, title, "layer (0 = nearest the input)")
        ax.grid(False, axis="x")
        if column == "first_change":
            _percent(ax.yaxis)
        if column == "settle":
            _thousands(ax, "y")
    _headline(fig, "Deeper layers move more at the start, take longer to settle and end less even",
              sub=f"Every layer that makes a choice, in all {kept.run.nunique()} runs ({len(kept)} layers).", top=0.8)
    return fig


def plot_evenness_by_layout(table, order):
    """Final evenness of every layer of every 4/8 layout (k = 2): rows are layouts, columns layers, without
    balancing (left) and with α = 0.01 (right). Cells of 8-expert layers are outlined. Mean over seeds."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    k2 = table[table.makes_choice & (table.top_k == 2) & table.alpha.isin([0, 0.01])].copy()
    k2["shape"] = k2.run.str.extract(r"moe_([\d-]+)_k")[0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(order) + 2.2), sharey=True)
    for ax, alpha in zip(axes, (0, 0.01)):
        part = k2[k2.alpha == alpha]
        grid = part.pivot_table(index="shape", columns="layer", values="evenness_end").reindex(order)
        seeds = part.groupby("shape").seed.nunique().reindex(order)
        image = heatmap(ax, grid, vmin=0.3, vmax=1, columns=[f"L{i}" for i in grid.columns],
                        title="No balancing" if alpha == 0 else "Balancing, α = 0.01",
                        xlabel="layer")
        for r, shape in enumerate(order):
            for c, count in enumerate(shape.split("-")):
                if count == "8":
                    ax.add_patch(Rectangle((c - 0.47, r - 0.45), 0.94, 0.9, fill=False, edgecolor=TEXT,
                                           linewidth=1.3))
        if alpha == 0:
            ax.set_yticks(range(len(order)), order, fontsize=8)
        for r, n in enumerate(seeds):
            if n == n:
                ax.annotate(f"{n:.0f} seed{'s' if n > 1 else ''}", (len(grid.columns) - 0.5, r), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=7, color=TEXT_2,
                            annotation_clip=False)
    _headline(fig, "Every layout loses evenness with depth; balancing lifts the late layers in every one of them",
              sub="Final evenness per layer. Outlined cells are 8-expert layers, the rest have 4. Mean over seeds; "
                  "a dash is a layout not run.", top=0.85)
    _colorbar(fig, image, axes, "final evenness", pad=0.05)
    return fig


def plot_evenness_by_k(table):
    """Final evenness for every k and layer, for 8 and 16 experts per layer (uniform layouts, no balancing)."""
    import matplotlib.pyplot as plt

    part = table[table.makes_choice & (table.alpha == 0)]
    counts = [8, 16]
    grids = []
    for count in counts:
        rows = part[(part.experts == count)]
        rows = rows[rows.groupby("run").experts.transform("nunique") == 1]
        uniform_k = rows.groupby("run").top_k.transform("nunique") == 1
        grids.append(rows[uniform_k].pivot_table(index="top_k", columns="layer", values="evenness_end"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1]})
    for ax, count, grid in zip(axes, counts, grids):
        image = heatmap(ax, grid, vmin=0.3, vmax=1, rows=[f"k = {k}" for k in grid.index],
                        columns=[f"L{i}" for i in grid.columns], title=f"{count} experts per layer", xlabel="layer",
                        fontsize=7.5)
    _headline(fig, "Each extra expert per token lifts evenness in almost every layer, and layer 7 trails at every k",
              sub="Final evenness, mean over seeds; uniform k, no balancing. k = E makes no choice and is left out.",
              top=0.86)
    _colorbar(fig, image, axes, "final evenness")
    return fig


def plot_balancing_by_layer(groups):
    """For each balancing strength (rows) and layer (columns): the lowest evenness reached during training and
    the final evenness, plus the dead experts per run. Mean over the runs in each group."""
    import matplotlib.pyplot as plt
    import pandas as pd

    lowest, final, dead = {}, {}, {}
    for name, runs in groups.items():
        curves = {layer: mean_curve([layer_curves(run, layer)[0] for run in runs]) for layer in range(8)}
        lowest[name] = {f"L{layer}": min(c) for layer, c in curves.items()}
        final[name] = {f"L{layer}": c[-1] for layer, c in curves.items()}
        dead[name] = sum(len(dead_experts(run)) for run in runs) / len(runs)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4), gridspec_kw={"width_ratios": [1, 1, 0.32]})
    heatmap(axes[0], pd.DataFrame(lowest).T, vmin=0.3, vmax=1, title="Lowest evenness during training",
            xlabel="layer")
    image = heatmap(axes[1], pd.DataFrame(final).T, vmin=0.3, vmax=1, title="Final evenness", xlabel="layer")
    axes[1].set_yticklabels([])
    names = list(groups)
    axes[2].barh(range(len(names)), [dead[n] for n in names], color=MOE, height=0.6, zorder=3)
    for y, n in enumerate(names):
        axes[2].annotate(f"{dead[n]:.1f}", (dead[n], y), xytext=(4, 0), textcoords="offset points", va="center",
                         fontsize=8, color=TEXT_2)
    axes[2].set_yticks(range(len(names)), [])
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, max(dead.values()) * 1.5 + 0.5)
    _style(axes[2], "Dead experts per run")
    axes[2].grid(False)
    axes[2].set_xticks([])
    axes[2].spines["bottom"].set_visible(False)
    _headline(fig, "Weak balancing still lets the late layers collapse; from α = 0.1 no layer dips below 0.92 and all end even",
              sub="8 experts, k = 2; each cell is the mean over seeds of one layer's evenness curve.", top=0.8)
    _colorbar(fig, image, axes[:2], "evenness")
    return fig


def plot_dead_grid(runs):
    """Dead experts per run for every uniform (expert count, k) setting without balancing."""
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = []
    for run in runs:
        if run["alpha"] == 0 and len(set(run["experts"])) == 1 and len(set(run["top_k"])) == 1 \
                and run["variant"] == "standard":
            rows.append({"experts": run["experts"][0], "k": run["top_k"][0], "dead": len(dead_experts(run)),
                         "possible": sum(run["experts"])})
    data = pd.DataFrame(rows)
    data = data[data.k < data.experts]  # k = E makes no choice
    grid = data.pivot_table(index="experts", columns="k", values="dead", aggfunc="mean")
    share = data.groupby(["experts", "k"]).apply(lambda g: g.dead.sum() / g.possible.sum()).unstack("k")
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.4))
    image = heatmap(axes[0], grid, fmt="{:.1f}", vmin=0, rows=[f"E = {e}" for e in grid.index],
                    columns=list(grid.columns), title="Dead experts per run", xlabel="experts per token (k)")
    _colorbar(fig, image, axes[0], "dead experts per run")
    image = heatmap(axes[1], share, fmt="{:.0%}", vmin=0, rows=[f"E = {e}" for e in share.index],
                    columns=list(share.columns), title="Share of all experts that die", xlabel="experts per token (k)")
    _colorbar(fig, image, axes[1], "share of experts", fmt="percent")
    _headline(fig, "Deaths pile up where many experts compete for two slots, and stop once k reaches about 6",
              sub="Uniform layouts without balancing, mean over seeds. A dash is a setting not run or with k = E (no choice).", top=0.8)
    return fig


def plot_seed_agreement(per_run, table):
    """Left: each setting's late-layer evenness with seed 0 against seed 1. Right: the same for every single
    layer. Points on the diagonal mean the two seeds agree."""
    import matplotlib.pyplot as plt
    import numpy as np

    runs = per_run[per_run.variant == "standard"].copy()
    runs["setting"] = runs["shape"] + " α" + runs.alpha.astype(str)
    late = runs.pivot_table(index="setting", columns="seed", values="late_evenness_end").dropna(subset=[0, 1])
    layers = table[table.makes_choice & ~table.frozen_router & (table.variant == "standard")].copy()
    layers["setting"] = layers.run.str.replace(r"_s\d+$", "", regex=True)
    single = layers.pivot_table(index=["setting", "layer"], columns="seed", values="evenness_end").dropna(subset=[0, 1])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, data, title in ((axes[0], late, f"Mean of layers 5-7 ({len(late)} settings)"),
                            (axes[1], single, f"Single layers ({len(single)} layers)")):
        ax.plot([0, 1.05], [0, 1.05], color=GRID, linewidth=1.5, zorder=1)
        ax.scatter(data[0], data[1], s=22, color=MOE, alpha=0.75, linewidths=0, zorder=3)
        gap = (data[0] - data[1]).abs()
        r = np.corrcoef(data[0], data[1])[0, 1]
        ax.annotate(f"r = {r:.2f}\nmedian gap {gap.median():.3f}\nlargest gap {gap.max():.2f}", (0.04, 0.96),
                    xycoords="axes fraction", va="top", fontsize=8.5, color=TEXT)
        ax.set_xlim(0.2, 1.03)
        ax.set_ylim(0.2, 1.03)
        ax.set_aspect("equal")
        _style(ax, title, "final evenness, seed 0", "final evenness, seed 1")
    _headline(fig, "Seeds agree on averages over layers, much less on single layers",
              sub="Every setting run with two seeds. On the grey diagonal the two seeds give the same evenness.",
              top=0.84)
    return fig


def plot_profile_compare(profiles, headline=None, sub=None):
    """Small panels, one per measure, comparing sets of runs side by side (e.g. full-width vs partitioned).

    profiles: {label: {measure: value}}; the first label is grey, the second orange."""
    import matplotlib.pyplot as plt

    labels = list(profiles)
    measures = list(profiles[labels[0]])
    colors = [MUTED, MOE][:len(labels)]
    fig, axes = plt.subplots(1, len(measures), figsize=(2.5 * len(measures), 3.1))
    for ax, measure in zip(axes, measures):
        values = [profiles[label][measure] for label in labels]
        ax.bar(range(len(labels)), values, color=colors, width=0.65, zorder=3)
        percent = "settled" in measure
        for x, v in enumerate(values):
            ax.annotate(f"{v:.0%}" if percent else f"{v:.2f}" if v < 10 else f"{v:,.0f}", (x, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(range(len(labels)), [label.replace(" ", "\n", 1) for label in labels], fontsize=8)
        ax.set_ylim(0, max(values) * 1.25)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        _style(ax, None)
        ax.set_title(measure, fontsize=9.5, color=TEXT, loc="left")
        ax.grid(False)
    if headline:
        _headline(fig, headline, sub=sub, top=0.74 if sub else 0.8)
    return fig
