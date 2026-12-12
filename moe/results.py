"""Final results of run.py runs as tables and plots, for MoEvsDense.ipynb and DesignChoices.ipynb.

Every finished run folder holds config.json, results.json (test loss, routing shares, parameter counts),
metrics.csv (one row per epoch) and probes.json (probe accuracies and loss by position, see moe/probes.py).
`load` reads them into one pandas table with a row per run. Each config file under configs/<study>/ names
its run folder through RunConfig.run_name(), so `studies` and `coverage` say which study a run belongs to
(one run can serve several) and which configs have not run yet.

Terms used in the tables:
    kind          dense_full (4h wide feed-forward), dense_active (as wide as an MoE's active experts),
                  moe, pt_dense (the pretrained checkpoint, fine-tuned), pt_dense_reinit (pretrained,
                  feed-forward re-initialized) or pt_moe (pretrained backbone, fresh experts)
    active        non-embedding parameters a token uses (attention + norms + the experts it is routed to)
    mlp_fraction  the share of the dense feed-forward a token uses: mean over layers of top_k / E
    busiest       mean over layers of the busiest expert's share of its layer's routing choices
"""

import csv
import glob
import json
import math
import os

from moe.dynamics import BLUE_RAMP, CATEGORICAL, MUTED, TEXT, TEXT_2, _label_ends, _style, ramp

NAN = float("nan")
KIND_COLORS = {"dense_full": TEXT, "moe": CATEGORICAL[0], "dense_active": CATEGORICAL[1],
               "pt_dense": TEXT, "pt_dense_reinit": MUTED, "pt_moe": CATEGORICAL[0]}
KIND_LABELS = {"dense_full": "dense_full (same size)", "moe": "MoE 8 experts, k = 2",
               "dense_active": "dense_active (same compute)"}


# ---------------------------------------------------------------------------------------------------
# Loading


def studies(configs_root="configs"):
    """One row per config file: study (its folder), config (file name), run (the folder run.py writes)."""
    from moe.config import RunConfig

    rows = []
    for path in sorted(glob.glob(os.path.join(configs_root, "*", "*.json"))):
        with open(path) as f:
            settings = json.load(f)
        settings.setdefault("tokenized_path", ".")  # not needed for the name; skips the $SCRATCH lookup
        settings.setdefault("num_proc", 1)
        cfg = RunConfig(**settings)
        rows.append({"study": os.path.basename(os.path.dirname(path)),
                     "config": os.path.splitext(os.path.basename(path))[0],
                     "run": cfg.run_name(), "seed": cfg.seed})
    return rows


def coverage(configs_root="configs", runs_root="runs"):
    """studies() plus `done`: whether the run folder has a results.json. A pandas DataFrame."""
    import pandas as pd

    table = pd.DataFrame(studies(configs_root))
    table["done"] = [os.path.exists(os.path.join(runs_root, run, "results.json")) for run in table.run]
    return table


def _kind(config):
    if config["num_experts_per_layer"] is None:
        if config.get("pretrained"):
            return "pt_dense_reinit" if config.get("reinit_mlp") else "pt_dense"
        return "dense_full" if config.get("mlp_width") is None else "dense_active"
    return "pt_moe" if config.get("pretrained") else "moe"


def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load_run(run_dir, run_studies=()):
    """One finished run as a flat dict (see the module docstring), or None if it has no results.json."""
    if not os.path.exists(os.path.join(run_dir, "results.json")):
        return None
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(run_dir, "results.json")) as f:
        results = json.load(f)
    metrics = _read_csv(os.path.join(run_dir, "metrics.csv"))
    experts = config["num_experts_per_layer"]
    top_k = config["top_k"] if isinstance(config["top_k"], list) else [config["top_k"]] * len(experts or [])
    shares = results.get("expert_shares") or []
    params = results.get("parameters", {})
    hidden = config.get("hidden_size") or 64
    return {
        "run": os.path.basename(os.path.normpath(run_dir)),
        "run_dir": run_dir,
        "studies": tuple(run_studies),
        "kind": _kind(config),
        "pretrained": bool(config.get("pretrained")),
        "hidden_size": hidden,
        "mlp_width": config.get("mlp_width"),
        "shape": "-".join(map(str, experts)) if experts else "dense",
        "experts": experts[0] if experts and len(set(experts)) == 1 else 0,  # 0 = dense or mixed counts
        "top_k": (top_k[0] if len(set(top_k)) == 1 else "-".join(map(str, top_k))) if experts else 0,
        "alpha": config["load_balance_alpha"] if experts else NAN,
        "scale_by_top_k": bool(config.get("scale_by_top_k")),
        "seed": config["seed"],
        "epochs_done": len(metrics),
        "test_loss": results["test_loss"],
        "valid_loss": results["best_valid_loss"],
        "load_entropy": results.get("load_entropy", NAN) if experts else NAN,
        "min_share": results.get("min_expert_share", NAN) if experts else NAN,
        "busiest": sum(max(layer) for layer in shares) / len(shares) if shares else NAN,
        "dead_experts": sum(share * len(layer) < 0.1 for layer in shares for share in layer),
        "non_embedding": params.get("non_embedding", NAN),
        "active": params.get("non_embedding_active", NAN),
        "mlp_fraction": (sum(k / e for k, e in zip(top_k, experts)) / len(experts) if experts
                         else (config.get("mlp_width") or 4 * hidden) / (4 * hidden)),
        "tokens_per_s": sum(float(m["tokens_per_s"]) for m in metrics) / len(metrics),
        "train_hours": results.get("train_time_s", NAN) / 3600,
    }


def load(runs_root="runs", configs_root="configs"):
    """Every finished run under runs_root, one row each, as a pandas DataFrame sorted by run name."""
    import pandas as pd

    by_run = {}
    for row in studies(configs_root):
        by_run.setdefault(row["run"], []).append(row["study"])
    rows = []
    for name in sorted(os.listdir(runs_root)):
        row = load_run(os.path.join(runs_root, name), sorted(set(by_run.get(name, []))))
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def in_study(table, study):
    """The rows of `table` whose run belongs to `study` (a configs/ folder name)."""
    return table[table.studies.apply(lambda names: study in names)]


def curves(table):
    """Validation and training loss after every epoch: one row per (run, epoch), from metrics.csv."""
    import pandas as pd

    rows = []
    for run in table.itertuples():
        for m in _read_csv(os.path.join(run.run_dir, "metrics.csv")):
            rows.append({"run": run.run, "epoch": int(m["epoch"]), "valid_loss": float(m["valid_loss"]),
                         "train_loss": float(m["train_loss"])})
    return pd.DataFrame(rows)


def _probes(run_dir):
    path = os.path.join(run_dir, "probes.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def probe_table(table):
    """Probe accuracy per (run, category): accuracy, stderr, n, group (knowledge / reasoning)."""
    import pandas as pd

    rows = []
    for run in table.itertuples():
        probes = _probes(run.run_dir)
        for category, result in (probes or {}).get("categories", {}).items():
            rows.append({"run": run.run, "category": category, **result})
    return pd.DataFrame(rows)


def position_table(table):
    """Test loss per (run, position bucket): start, end (token positions), loss, tokens."""
    import pandas as pd

    rows = []
    for run in table.itertuples():
        probes = _probes(run.run_dir)
        for bucket in (probes or {}).get("loss_by_position", []):
            rows.append({"run": run.run, **bucket})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
# Summaries


def setting_columns(table):
    """The columns that identify a setting apart from its seed."""
    return ["kind", "hidden_size", "shape", "top_k", "alpha", "scale_by_top_k"]


def by_setting(table, value="test_loss"):
    """Mean, sd and count of `value` over the seeds of each setting."""
    keys = setting_columns(table)
    grouped = table.groupby(keys, dropna=False)[value]
    out = grouped.agg(["mean", "std", "count"]).reset_index()
    return out.rename(columns={"mean": value, "std": "sd", "count": "seeds"})


def seed_spread(table, value="test_loss"):
    """Per setting with at least two seeds: the seeds' values, their spread (max - min) and seed0 - seed1."""
    import pandas as pd

    rows = []
    for key, group in table.groupby(setting_columns(table), dropna=False):
        if len(group) < 2:
            continue
        values = dict(zip(group.seed, group[value]))
        rows.append({**dict(zip(setting_columns(table), key)), "seeds": len(group),
                     "spread": max(values.values()) - min(values.values()),
                     "s0_minus_s1": values.get(0, NAN) - values.get(1, NAN)})
    return pd.DataFrame(rows)


def gap_recovered(dense_full, moe, dense_active):
    """The share of the dense_active -> dense_full loss gap that the MoE closes (1 = all of it)."""
    return (dense_active - moe) / (dense_active - dense_full)


def compute_fit(table):
    """Least-squares fit: test_loss = a + b * log2(active) + c * log2(mean expert count), one point per run.

    b: loss change per doubling of the parameters a token uses. c: per doubling of the expert count at
    the same active parameters (negative = more experts help). Returns (coefficients dict, residuals Series).
    """
    import numpy as np

    experts = table["shape"].apply(lambda shape: np.mean([int(e) for e in shape.split("-")]))
    X = np.column_stack([np.ones(len(table)), np.log2(table["active"]), np.log2(experts)])
    y = table["test_loss"].to_numpy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coef
    dof = max(len(y) - 3, 1)
    cov = (residual @ residual / dof) * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    names = ("intercept", "per_doubling_active", "per_doubling_experts")
    out = {name: float(value) for name, value in zip(names, coef)}
    out.update({name + "_se": float(value) for name, value in zip(names, se)})
    out["residual_sd"] = float(residual.std(ddof=3)) if len(y) > 3 else NAN
    import pandas as pd
    return out, pd.Series(residual, index=table.index, name="residual")


# ---------------------------------------------------------------------------------------------------
# Plots (matplotlib, imported when called)


def _dots(ax, xs, ys, color, size=22, alpha=0.75):
    ax.scatter(xs, ys, s=size, color=color, alpha=alpha, linewidths=0, zorder=3)


def plot_size_study(table):
    """Left: test loss by model width for the three models (dots = seeds, line = mean).
    Right: the share of the dense_active -> dense_full gap the MoE recovers at each width."""
    import matplotlib.pyplot as plt

    kinds = ["dense_active", "moe", "dense_full"]
    means = table.groupby(["kind", "hidden_size"]).test_loss.mean()
    sizes = sorted(table.hidden_size.unique())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    ends = []
    for kind in kinds:
        rows = table[table.kind == kind]
        _dots(left, rows.hidden_size, rows.test_loss, KIND_COLORS[kind])
        ys = [means[kind, h] for h in sizes]
        left.plot(sizes, ys, color=KIND_COLORS[kind], linewidth=1.8, zorder=2)
        ends.append(ys)
    left.set_xscale("log", base=2)
    left.set_xticks(sizes, [f"h = {h}" for h in sizes])
    left.set_xlim(sizes[0] / 1.3, sizes[-1] * 2.2)
    _style(left, "Test loss by width", "model width (log scale)", "test loss (lower is better)")
    _label_ends(left, sizes, ends, [KIND_LABELS[k] for k in kinds], [KIND_COLORS[k] for k in kinds])
    recovered = [gap_recovered(means["dense_full", h], means["moe", h], means["dense_active", h]) for h in sizes]
    bars = right.bar([f"h = {h}" for h in sizes], recovered, color=CATEGORICAL[0], width=0.55, zorder=3)
    for bar, value in zip(bars, recovered):
        right.annotate(f"{value:.0%}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 4),
                       textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    right.set_ylim(0, 1)
    right.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _style(right, "Share of the gap the MoE recovers", None, "0% = dense_active, 100% = dense_full")
    right.grid(False, axis="x")
    fig.tight_layout()
    return fig


def plot_gap_over_training(table, epochs):
    """The share of the gap the MoE recovers after each epoch, one line per width (validation loss)."""
    import matplotlib.pyplot as plt

    merged = epochs.merge(table[["run", "kind", "hidden_size"]], on="run")
    means = merged.groupby(["hidden_size", "kind", "epoch"]).valid_loss.mean()
    sizes = sorted(table.hidden_size.unique())
    colors = ramp(len(sizes))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    steps = sorted(merged.epoch.unique())
    ys = []
    for h, color in zip(sizes, colors):
        y = [gap_recovered(means[h, "dense_full", e], means[h, "moe", e], means[h, "dense_active", e]) for e in steps]
        ax.plot(steps, y, color=color, linewidth=2, marker="o", markersize=4)
        ys.append(y)
    ax.set_ylim(0, 1)
    ax.set_xlim(steps[0] - 0.2, steps[-1] + 0.9)
    ax.set_xticks(steps)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _style(ax, "Share of the gap the MoE recovers, epoch by epoch", "epoch", "gap recovered (validation loss)")
    _label_ends(ax, steps, ys, [f"h = {h}" for h in sizes], colors)
    fig.tight_layout()
    return fig


def plot_position(table, positions):
    """Left: test loss by token position at each width (three models). Right: gap recovered by position."""
    import matplotlib.pyplot as plt

    merged = positions.merge(table[["run", "kind", "hidden_size"]], on="run")
    merged["middle"] = (merged.start + merged.end) / 2
    means = merged.groupby(["hidden_size", "kind", "middle"]).loss.mean()
    sizes = sorted(table.hidden_size.unique())
    middles = sorted(merged.middle.unique())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    styles = {"dense_active": ":", "moe": "-", "dense_full": "--"}
    for h, color in zip(sizes, ramp(len(sizes))):
        for kind in ("dense_active", "moe", "dense_full"):
            left.plot(middles, [means[h, kind, m] for m in middles], color=color, linestyle=styles[kind], linewidth=1.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=TEXT_2, linestyle=styles[k], label=KIND_LABELS[k]) for k in styles]
    handles += [Line2D([], [], color=c, linewidth=3, label=f"h = {h}") for h, c in zip(sizes, ramp(len(sizes)))]
    left.legend(handles=handles, frameon=False, fontsize=8, labelcolor=TEXT_2)
    _style(left, "Test loss by position in the story", "token position", "test loss")
    ys = []
    for h, color in zip(sizes, ramp(len(sizes))):
        y = [gap_recovered(means[h, "dense_full", m], means[h, "moe", m], means[h, "dense_active", m]) for m in middles]
        right.plot(middles, y, color=color, linewidth=2)
        ys.append(y)
    right.set_ylim(0, 1)
    right.set_xlim(middles[0], middles[-1] * 1.12)
    right.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _style(right, "Share of the gap the MoE recovers, by position", "token position", "gap recovered")
    _label_ends(right, middles, ys, [f"h = {h}" for h in sizes], ramp(len(sizes)))
    fig.tight_layout()
    return fig


def plot_probes(table, probes, series="kind", panels="hidden_size", series_order=None, labels=None, colors=None):
    """Probe accuracy by category: one panel per `panels` value, one dot per run, a bar per series mean.
    Error bars: +-1 standard error of one run's accuracy (from the number of probe items)."""
    import matplotlib.pyplot as plt

    merged = probes.merge(table[["run", series, panels]], on="run")
    categories = list(dict.fromkeys(probes.category))
    names = series_order or list(dict.fromkeys(merged[series]))
    colors = colors or dict(zip(names, [KIND_COLORS.get(n, c) for n, c in zip(names, CATEGORICAL * 2)]))
    panel_values = sorted(merged[panels].unique())
    fig, axes = plt.subplots(1, len(panel_values), figsize=(4 * len(panel_values), 0.45 * len(categories) + 1.6),
                             sharey=True, squeeze=False)
    offset = {name: (i - (len(names) - 1) / 2) * 0.22 for i, name in enumerate(names)}
    for ax, value in zip(axes[0], panel_values):
        part = merged[merged[panels] == value]
        for y, category in enumerate(categories):
            for name in names:
                rows = part[(part.category == category) & (part[series] == name)]
                if rows.empty:
                    continue
                yy = y + offset[name]
                ax.errorbar(rows.accuracy, [yy] * len(rows), xerr=rows.stderr, fmt="o", markersize=4,
                            color=colors[name], alpha=0.8, elinewidth=0.8, capsize=0, zorder=3)
        ax.axvline(0.5, color=MUTED, linewidth=1, zorder=1)
        ax.set_yticks(range(len(categories)), categories, fontsize=8, color=TEXT_2)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        _style(ax, f"{panels.replace('_', ' ')} = {value}", "accuracy (0.5 = chance)")
        ax.grid(False, axis="y")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", color=colors[n], label=(labels or KIND_LABELS).get(n, n))
               for n in names]
    fig.legend(handles=handles, loc="upper right", ncol=len(names), frameon=False, fontsize=8, labelcolor=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def plot_compute(table, color_by="experts", label=None, fit=None, title="Test loss against active parameters"):
    """Test loss (y) against active non-embedding parameters (x, log scale), one dot per run, colored by
    `color_by` (ordinal blue ramp). Runs that share an expert count and differ in top_k are joined by a line
    through their seed means. fit: compute_fit() coefficients, drawn as one line per expert count."""
    import matplotlib.pyplot as plt
    import numpy as np

    values = sorted(table[color_by].unique())
    colors = dict(zip(values, ramp(len(values))))
    fig, ax = plt.subplots(figsize=(9, 5))
    for value in values:
        rows = table[table[color_by] == value]
        _dots(ax, rows.active, rows.test_loss, colors[value], size=26)
        means = rows.groupby("active").test_loss.mean()
        if len(means) > 1:
            ax.plot(means.index, means.values, color=colors[value], linewidth=1, alpha=0.6, zorder=2)
    if fit is not None:
        xs = np.geomspace(table.active.min(), table.active.max(), 50)
        for value in values:
            if not value:
                continue
            y = fit["intercept"] + fit["per_doubling_active"] * np.log2(xs) + fit["per_doubling_experts"] * np.log2(value)
            ax.plot(xs, y, color=colors[value], linewidth=1, linestyle="--", zorder=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.xaxis.set_minor_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    _style(ax, title, "active non-embedding parameters per token (log scale)", "test loss (lower is better)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", color=colors[v], label=(label or "{}").format(v)) for v in values]
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper right")
    fig.tight_layout()
    return fig


def plot_sweep(table, x, series=None, y="test_loss", xlabel=None, ylabel=None, title=None, xlog=False,
               series_label="{}", ax=None, reference=None):
    """`y` against `x` (dots = seeds, line = mean), one line per `series` value (ordinal blue ramp).
    reference: {label: value} drawn as gray horizontal lines."""
    import matplotlib.pyplot as plt

    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 3.8))
    groups = [(None, table)] if series is None else list(table.groupby(series))
    colors = [CATEGORICAL[0]] if series is None else ramp(len(groups))
    xs_all, ys_all, labels = [], [], []
    for (value, rows), color in zip(groups, colors):
        _dots(ax, rows[x], rows[y], color)
        means = rows.groupby(x)[y].mean()
        ax.plot(means.index, means.values, color=color, linewidth=1.8, zorder=2)
        xs_all.append(list(means.index))
        ys_all.append(list(means.values))
        labels.append(series_label.format(value))
    for name, value in (reference or {}).items():
        ax.axhline(value, color=MUTED, linewidth=1, zorder=1)
        ax.annotate(name, (0, value), xycoords=("axes fraction", "data"), xytext=(4, 3),
                    textcoords="offset points", fontsize=8, color=TEXT_2)
    if xlog:
        from matplotlib.ticker import NullFormatter
        ax.set_xscale("symlog" if (table[x] <= 0).any() else "log", **({"linthresh": 1e-3} if (table[x] <= 0).any() else {}))
        ax.xaxis.set_minor_formatter(NullFormatter())
    _style(ax, title, xlabel or x, ylabel or y)
    if series is not None:
        for xs, ys, label, color in zip(xs_all, ys_all, labels, colors):
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=color)
    if own:
        fig.tight_layout()
        return fig
    return ax


def plot_dots(table, row, series, y="test_loss", title=None, xlabel="test loss (lower is better)",
              series_label="{}", row_order=None):
    """Dot plot: one row per `row` value, one dot per run, colored by `series`; a short bar at each mean."""
    import matplotlib.pyplot as plt

    rows = row_order or list(dict.fromkeys(table[row]))
    names = sorted(table[series].unique())
    color = dict(zip(names, CATEGORICAL))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.5))
    offset = {name: (i - (len(names) - 1) / 2) * 0.22 for i, name in enumerate(names)}
    for i, label in enumerate(rows):
        for name in names:
            values = table[(table[row] == label) & (table[series] == name)][y]
            if values.empty:
                continue
            yy = i + offset[name]
            _dots(ax, values, [yy] * len(values), color[name], size=26)
            if len(values) > 1:
                ax.plot([values.mean()] * 2, [yy - 0.09, yy + 0.09], color=color[name], linewidth=2.5, zorder=4)
    ax.set_yticks(range(len(rows)), rows, fontsize=8, color=TEXT_2)
    ax.invert_yaxis()
    _style(ax, title, xlabel)
    ax.grid(False, axis="y")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", color=color[n], label=series_label.format(n)) for n in names]
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower right",
              bbox_to_anchor=(1, 1), ncol=len(names))
    fig.tight_layout()
    return fig


def start_loss(table):
    """Validation loss at step 0, before any training (steps.csv's first row), as a Series indexed like table."""
    import pandas as pd

    values = []
    for run in table.itertuples():
        path = os.path.join(run.run_dir, "steps.csv")
        rows = _read_csv(path) if os.path.exists(path) else []
        values.append(float(rows[0]["valid_loss"]) if rows and rows[0]["step"] == "0" else NAN)
    return pd.Series(values, index=table.index, name="step0_valid_loss")


def paired(table, baseline, by="shape", value="test_loss"):
    """Each run's `value` minus the same seed's run whose `by` equals `baseline` (same alpha), so seed-level
    luck cancels. Returns rows with by, seed, alpha, value, difference."""
    base = table[table[by] == baseline].set_index(["seed", "alpha"])[value]
    out = table[[by, "seed", "alpha", value]].copy()
    out["difference"] = [row[value] - base.get((row.seed, row.alpha), NAN) for _, row in out.iterrows()]
    return out
