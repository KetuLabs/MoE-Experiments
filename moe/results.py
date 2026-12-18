"""Final results of run.py runs as tables and plots, for notebooks/01.MoEvsDense.ipynb and notebooks/02.DesignChoices.ipynb.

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
    evenness      mean over layers of moe.dynamics.evenness: (H - log k) / (log E - log k) of the layer's
                  routing shares, 1 = every expert equally used, 0 = all choices on k experts. Layers that make
                  no choice (k = E) or whose router gets no gradient are left out, as in notebooks/03.ExpertDynamics.ipynb.
                  (load_entropy, H / log E, is kept for reference: it is not rescaled for k, so it reads higher
                  and rises with k on its own.)
"""

import csv
import glob
import json
import os

from moe.dynamics import evenness as _evenness
from moe.dynamics import (CATEGORICAL, DENSE_ACTIVE, DENSE_FULL, GRID, MOE, MUTED, ORANGE_RAMP, TEXT, TEXT_2,
                          _colorbar, _headline, _label_ends, _name_ends, _ordinal, _percent, _style, heatmap)

NAN = float("nan")
KIND_COLORS = {"dense_full": DENSE_FULL, "moe": MOE, "dense_active": DENSE_ACTIVE,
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


def _run_evenness(config, top_k, shares):
    """Mean evenness over the layers that make a choice and whose router learns (see the module docstring)."""
    frozen = config.get("load_balance_alpha", 0) == 0 and config.get("router_z_alpha", 0) == 0
    values = [_evenness(layer, k) for layer, k in zip(shares, top_k)
              if k < len(layer) and not (k == 1 and frozen)]
    return sum(values) / len(values) if values else NAN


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
        "evenness": _run_evenness(config, top_k, shares) if experts else NAN,
        "load_entropy": results.get("load_entropy", NAN) if experts else NAN,
        "min_share": results.get("min_expert_share", NAN) if experts else NAN,
        "busiest": sum(max(layer) for layer in shares) / len(shares) if shares else NAN,
        "dead_experts": sum(share * len(layer) < 0.1 for layer in shares for share in layer),
        "total_parameters": params.get("total", NAN),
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


def compute_fit(table, seed_effect=True):
    """Least-squares fit: test_loss = a + b * log2(active) + c * log2(mean expert count) [+ one offset per seed
    after the first], one point per run.

    b: loss change per doubling of the parameters a token uses. c: per doubling of the expert count at
    the same active parameters (negative = more experts help). The seed offsets take out the consistent
    seed-to-seed difference (notebooks/02.DesignChoices.ipynb, section 2), so it does not end up in the standard errors.
    Returns (coefficients dict with *_se, r2, residual_sd, runs; fitted values as a Series indexed like table).
    """
    import numpy as np
    import pandas as pd

    experts = table["shape"].apply(lambda shape: np.mean([int(e) for e in shape.split("-")]))
    columns = [np.ones(len(table)), np.log2(table["active"]), np.log2(experts)]
    seeds = sorted(table.seed.unique())[1:] if seed_effect else []
    columns += [(table.seed == s).to_numpy(float) for s in seeds]
    X = np.column_stack(columns)
    y = table["test_loss"].to_numpy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    residual = y - fitted
    dof = max(len(y) - X.shape[1], 1)
    cov = (residual @ residual / dof) * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    names = ["intercept", "per_doubling_active", "per_doubling_experts"] + [f"seed_{s}_offset" for s in seeds]
    out = {name: float(value) for name, value in zip(names, coef)}
    out.update({name + "_se": float(value) for name, value in zip(names, se)})
    out["r2"] = float(1 - residual @ residual / ((y - y.mean()) @ (y - y.mean())))
    out["residual_sd"] = float(np.sqrt(residual @ residual / dof))
    out["runs"] = len(y)
    return out, pd.Series(fitted, index=table.index, name="fitted")


def fit_table(uniform, elbow=0.5):
    """compute_fit on every run, then separately below and above the elbow in k / E: a small styled table."""
    import pandas as pd

    parts = {"all runs": uniform, f"k / E ≤ {elbow:.0%}": uniform[uniform.k_over_E <= elbow],
             f"k / E > {elbow:.0%}": uniform[uniform.k_over_E > elbow]}
    rows = []
    for name, part in parts.items():
        fit, _ = compute_fit(part)
        rows.append({"runs": name + f" ({fit['runs']})",
                     "per doubling of a token's parameters": f"{fit['per_doubling_active']:+.3f} ± {fit['per_doubling_active_se']:.3f}",
                     "per doubling of the expert count": f"{fit['per_doubling_experts']:+.3f} ± {fit['per_doubling_experts_se']:.3f}",
                     "seed 1 vs seed 0": f"{fit.get('seed_1_offset', NAN):+.3f}",
                     "R²": f"{fit['r2']:.2f}", "residual sd": f"{fit['residual_sd']:.3f}"})
    return pd.DataFrame(rows).style.hide()


def _styled(frame, gradient=None, reverse=()):
    """A compact styled table: no index, blue shading on the `gradient` columns (darker = lower for those in
    `reverse`, else darker = higher)."""
    from matplotlib.colors import LinearSegmentedColormap

    from moe.dynamics import BLUES

    blues = LinearSegmentedColormap.from_list("blues", BLUES[:3])
    styled = frame.style.hide()
    for column in gradient or []:
        styled = styled.background_gradient(cmap=blues.reversed() if column in reverse else blues, subset=[column])
    return styled


def size_summary(table):
    """MoEvsDense in numbers: per width, each model's test loss (mean of seeds), the share of the gap the MoE
    closes, and the largest seed spread of any model at that width."""
    import pandas as pd

    means = table.groupby(["hidden_size", "kind"]).test_loss.mean().unstack("kind")
    spread = table.groupby(["hidden_size", "kind"]).test_loss.agg(lambda v: v.max() - v.min()).unstack("kind")
    frame = pd.DataFrame({"width": [f"h = {h}" for h in means.index],
                          "dense_active": means.dense_active.values, "MoE": means.moe.values,
                          "dense_full": means.dense_full.values,
                          "gap closed": gap_recovered(means.dense_full, means.moe, means.dense_active).values,
                          "largest seed spread": spread.max(1).values})
    return _styled(frame, ["gap closed"]).format({"dense_active": "{:.3f}", "MoE": "{:.3f}", "dense_full": "{:.3f}",
                                                  "gap closed": "{:.0%}", "largest seed spread": "{:.3f}"})


def balancing_summary(lb):
    """DesignChoices section 6 in numbers: per alpha, the seeds run, mean test loss, the paired change against
    alpha = 0 and against alpha = 0.01 (same seeds only), evenness, and dead experts per run."""
    import pandas as pd

    loss = lb.pivot_table(index="seed", columns="alpha", values="test_loss")
    rows = []
    for alpha in sorted(lb.alpha.unique()):
        part = lb[lb.alpha == alpha]
        vs = {}
        for ref in (0.0, 0.01):
            both = loss[[ref, alpha]].dropna() if ref != alpha else None
            vs[ref] = (both[alpha] - both[ref]).mean() if both is not None and len(both) else NAN
            vs[f"n{ref}"] = len(both) if both is not None else 0
        rows.append({"α": f"{alpha:g}", "seeds": ", ".join(str(s) for s in sorted(part.seed)),
                     "test loss": part.test_loss.mean(),
                     "vs. α = 0 (same seed)": vs[0.0], "vs. α = 0.01 (same seed)": vs[0.01],
                     "evenness": part.evenness.mean(), "dead experts per run": part.dead_experts.mean()})
    frame = pd.DataFrame(rows)
    return _styled(frame, ["test loss", "evenness"], reverse=("test loss",)).format(
        {"test loss": "{:.3f}", "vs. α = 0 (same seed)": "{:+.3f}", "vs. α = 0.01 (same seed)": "{:+.3f}",
         "evenness": "{:.2f}", "dead experts per run": "{:.1f}"}, na_rep="–")


# ---------------------------------------------------------------------------------------------------
# Plots (matplotlib, imported when called)


def _gap_table(table, value, by):
    """Gap recovered for each width and each value of `by` (e.g. epoch), from seed means of `value`."""
    means = table.groupby(["hidden_size", by, "kind"])[value].mean().unstack("kind")
    return gap_recovered(means.dense_full, means.moe, means.dense_active).unstack(by)


def plot_size_study(table):
    """Left: test loss by width for the three models, the band between the two dense models shaded.
    Right: where the MoE sits on a track from dense_active (0%) to dense_full (100%) at each width.
    Every point is a mean over seeds."""
    import matplotlib.pyplot as plt

    kinds = ["dense_active", "moe", "dense_full"]
    means = table.groupby(["kind", "hidden_size"]).test_loss.mean()
    sizes = sorted(table.hidden_size.unique())
    seeds = table.seed.nunique()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})

    lines = {kind: [means[kind, h] for h in sizes] for kind in kinds}
    left.fill_between(sizes, lines["dense_full"], lines["dense_active"], color=GRID, alpha=0.7, linewidth=0, zorder=1)
    for kind in kinds:
        left.plot(sizes, lines[kind], color=KIND_COLORS[kind], linewidth=2, marker="o", markersize=5, zorder=3)
    left.set_xscale("log", base=2)
    left.set_xticks(sizes, [f"h = {h}" for h in sizes])
    left.minorticks_off()
    left.set_xlim(sizes[0] / 1.6, sizes[-1] * 2.3)
    _style(left, f"Test loss by model width (mean of {seeds} seeds)", None, "test loss (lower is better)")
    _label_ends(left, sizes, [lines[k] for k in kinds], [KIND_LABELS[k] for k in kinds],
                min_gap=0.035)
    x = sizes[0] / 1.13
    low, high = lines["dense_full"][0], lines["dense_active"][0]
    left.plot([x, x], [low, high], color=TEXT_2, linewidth=1, zorder=2)
    for y in (low, high):
        left.plot([x, x * 1.03], [y, y], color=TEXT_2, linewidth=1, zorder=2)
    left.annotate("the gap", (x, (low + high) / 2), xytext=(-4, 0), textcoords="offset points", ha="right",
                  va="center", fontsize=8, color=TEXT_2, style="italic")

    share = [gap_recovered(means["dense_full", h], means["moe", h], means["dense_active", h]) for h in sizes]
    rows = list(range(len(sizes)))[::-1]
    for y, h, s in zip(rows, sizes, share):
        right.plot([0, 1], [y, y], color=GRID, linewidth=7, solid_capstyle="round", zorder=1)
        right.scatter([0], [y], s=60, color=KIND_COLORS["dense_active"], zorder=3, linewidths=0)
        right.scatter([1], [y], s=60, color=KIND_COLORS["dense_full"], zorder=3, linewidths=0)
        right.scatter([s], [y], s=110, color=KIND_COLORS["moe"], zorder=4, edgecolors="white", linewidths=2)
        right.annotate(f"{s:.0%}", (s, y), xytext=(0, 9), textcoords="offset points", ha="center",
                       fontsize=10, color=TEXT, fontweight="bold")
    top = rows[0]
    right.annotate("dense_active\n(same compute)", (0, top), xytext=(0, 26), textcoords="offset points",
                   ha="center", fontsize=8, color=KIND_COLORS["dense_active"])
    right.annotate("dense_full\n(same size)", (1, top), xytext=(0, 26), textcoords="offset points",
                   ha="center", fontsize=8, color=DENSE_FULL)
    right.set_yticks(rows, [f"h = {h}" for h in sizes])
    right.set_ylim(-0.6, len(sizes) - 0.1)
    right.set_xlim(-0.12, 1.12)
    right.set_xticks([0, 0.5, 1])
    _percent(right.xaxis)
    _style(right, "Where the MoE lands in the gap", "share of the gap closed")
    right.grid(False)
    right.spines["left"].set_visible(False)
    right.spines["bottom"].set_visible(False)
    _headline(fig, "The MoE closes about two-thirds of the gap between its two dense matches, at every width",
              top=0.9)
    return fig


def plot_gap_consistency(table, epochs, positions):
    """The share of the gap the MoE closes, one line per width: left after every epoch (validation loss),
    right by token position in the story (test loss). Same y-axis, so flat lines mean nothing changes."""
    import matplotlib.pyplot as plt

    sizes = sorted(table.hidden_size.unique())
    colors = [ORANGE_RAMP[round(i * (len(ORANGE_RAMP) - 1) / max(len(sizes) - 1, 1))] for i in range(len(sizes))]
    kinds = table[["run", "kind", "hidden_size"]]
    by_epoch = _gap_table(epochs.merge(kinds, on="run"), "valid_loss", "epoch")
    pos = positions.merge(kinds, on="run").assign(middle=lambda d: (d.start + d.end) / 2)
    by_position = _gap_table(pos, "loss", "middle")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True)
    for ax, data, title, xlabel in ((left, by_epoch, "After each epoch", "epoch"),
                                    (right, by_position, "Along the story", "token position")):
        xs = list(data.columns)
        ys = [list(data.loc[h]) for h in sizes]
        for y, color in zip(ys, colors):
            ax.plot(xs, y, color=color, linewidth=2, marker="o" if ax is left else None, markersize=4, zorder=3)
        ax.set_ylim(0, 1)
        ax.set_xlim(xs[0] - (xs[-1] - xs[0]) * 0.04, xs[-1] + (xs[-1] - xs[0]) * 0.16)
        _percent(ax.yaxis)
        _style(ax, title, xlabel, "share of the gap closed" if ax is left else None)
        _label_ends(ax, xs, ys, [f"h = {h}" for h in sizes], colors, min_gap=0.06)
    left.set_xticks(list(by_epoch.columns))
    for ax in (left, right):
        ax.annotate("dense_full", (ax.get_xlim()[0], 1), xytext=(4, -10), textcoords="offset points",
                    fontsize=7.5, color=DENSE_FULL)
        ax.annotate("dense_active", (ax.get_xlim()[0], 0), xytext=(4, 4), textcoords="offset points",
                    fontsize=7.5, color=DENSE_ACTIVE)
    _headline(fig, "The MoE's place in the gap is set early and holds along the whole story", top=0.89)
    return fig


def probe_gaps(table, probes):
    """For every probe category and width: accuracy differences between the two seeds of one model, and
    between two different models trained with the same seed. One row per pair."""
    import itertools
    import pandas as pd

    merged = probes.merge(table[["run", "kind", "hidden_size", "seed"]], on="run")
    rows = []
    for (h, category), part in merged.groupby(["hidden_size", "category"]):
        acc = part.set_index(["kind", "seed"]).accuracy
        kinds = list(dict.fromkeys(part.kind))
        seeds = sorted(part.seed.unique())
        for kind in kinds:
            for a, b in itertools.combinations(seeds, 2):
                rows.append({"pair": "seeds", "hidden_size": h, "category": category,
                             "gap": abs(acc[kind, a] - acc[kind, b])})
        for seed in seeds:
            for a, b in itertools.combinations(kinds, 2):
                rows.append({"pair": "models", "hidden_size": h, "category": category,
                             "gap": abs(acc[a, seed] - acc[b, seed])})
    return pd.DataFrame(rows)


def plot_probe_noise(gaps):
    """Two strips of accuracy differences (one dot per pair, all categories and widths), medians marked."""
    import matplotlib.pyplot as plt
    import numpy as np

    groups = [("models", "two models,\nsame seed", TEXT_2), ("seeds", "same model,\ntwo seeds", MUTED)]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 3.1))
    for y, (pair, label, color) in enumerate(groups):
        values = gaps[gaps.pair == pair].gap * 100
        ax.scatter(values, y + rng.uniform(-0.17, 0.17, len(values)), s=16, color=color, alpha=0.7,
                   linewidths=0, zorder=3)
        median = values.median()
        ax.plot([median, median], [y - 0.3, y + 0.3], color=TEXT, linewidth=2, zorder=4)
        ax.annotate(f"median {median:.1f}", (median, y + 0.3), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=TEXT, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none"))
    ax.set_yticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylim(-0.6, len(groups) - 0.05)
    ax.set_xlim(left=-0.5)
    _style(ax, "One dot per pair, for each probe category at each width",
           "difference in accuracy (percentage points)")
    ax.grid(False, axis="y")
    _headline(fig, "Two seeds of one model disagree on the probes as much as two different models do", top=0.87)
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


def plot_speed(table):
    """Training speed (tokens per second, mean over seeds) for the three models at each width."""
    import matplotlib.pyplot as plt
    import numpy as np

    kinds = ["dense_full", "moe", "dense_active"]
    speed = table.groupby(["hidden_size", "kind"]).tokens_per_s.mean().unstack("kind")[kinds] / 1000
    sizes = list(speed.index)
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    height = 0.26
    for i, kind in enumerate(kinds):
        ys = np.arange(len(sizes)) + (i - 1) * height
        ax.barh(ys, speed[kind], height=height * 0.85, color=KIND_COLORS[kind], zorder=3)
        for y, value in zip(ys, speed[kind]):
            ax.annotate(f"{value:.0f}k", (value, y), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=TEXT_2)
    for y, h in enumerate(sizes):
        slower = speed.loc[h, ["dense_full", "dense_active"]].mean() / speed.loc[h, "moe"]
        ax.annotate(f"MoE {slower:.1f}x slower", (speed.loc[h].max(), y), xytext=(40, 0),
                    textcoords="offset points", va="center", fontsize=9, color=MOE, fontweight="bold")
    ax.set_yticks(range(len(sizes)), [f"h = {h}" for h in sizes])
    ax.invert_yaxis()
    ax.set_xlim(0, speed.values.max() * 1.45)
    _style(ax, "Training speed on one H100 MIG slice (mean of seeds)", "thousand tokens per second")
    ax.grid(False, axis="y")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=KIND_COLORS[k], label=KIND_LABELS[k]) for k in kinds], frameon=False,
              fontsize=8, labelcolor=TEXT_2, loc="lower right")
    _headline(fig, "The MoE does a quarter of the feed-forward work but trains slower than either dense model",
              top=0.87)
    return fig


def _millions(n):
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def plot_model_sizes(table):
    """For every width and model: the weights it stores (hollow) and the weights one token uses (filled),
    on a log scale. Embeddings are left out (the same in all three)."""
    import matplotlib.pyplot as plt

    kinds = ["dense_full", "moe", "dense_active"]
    sizes = sorted(table.hidden_size.unique())
    first = table.groupby(["hidden_size", "kind"])[["non_embedding", "active"]].first()
    fig, ax = plt.subplots(figsize=(11, 4.6))
    y, ticks, labels = 0, [], []
    for h in sizes:
        for kind in kinds:
            stored, used = first.loc[(h, kind)]
            color = KIND_COLORS[kind]
            ax.plot([used, stored], [y, y], color=color, linewidth=2, alpha=0.5, zorder=2)
            ax.scatter([stored], [y], s=70, facecolors="white", edgecolors=color, linewidths=2, zorder=3)
            ax.scatter([used], [y], s=70, color=color, zorder=4, linewidths=0)
            if stored / used > 1.2:
                ax.annotate(f"uses {_millions(used)}", (used, y), xytext=(-8, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=8, color=color)
                ax.annotate(f"stores {_millions(stored)}", (stored, y), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=8, color=color)
            else:
                ax.annotate(f"stores and uses {_millions(stored)}", (stored, y), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=8, color=color)
            ticks.append(y)
            labels.append(f"h = {h}   {kind}")
            y += 1
        y += 0.8
    ax.set_xscale("log")
    ax.set_yticks(ticks, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(first.active.min() / 2.2, first.non_embedding.max() * 2.6)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _millions(v)))
    _style(ax, None, "non-embedding parameters (log scale)")
    ax.grid(False, axis="y")
    small = table[(table.hidden_size == sizes[0]) & (table.kind == "dense_full")].iloc[0]
    embedding = small.total_parameters - small.non_embedding
    _headline(fig, "The MoE stores as many weights as dense_full but each token uses only as many as dense_active",
              sub="Hollow: weights the model stores. Filled: weights one token passes through (attention, norms and "
                  "the 2 experts it is routed to).\n"
                  f"Embeddings (the same in all three) are left out: at h = {sizes[0]} they hold {_millions(embedding)} of "
                  f"dense_full's {_millions(small.total_parameters)} weights ({embedding / small.total_parameters:.0%}), "
                  "for a 50,257-token vocabulary.", top=0.83)
    return fig


def plot_learning_curves(table, epochs):
    """Validation loss after every epoch, one panel per width, one line per model (mean of seeds), with the
    final value at the end of each line."""
    import matplotlib.pyplot as plt

    kinds = ["dense_active", "moe", "dense_full"]
    merged = epochs.merge(table[["run", "kind", "hidden_size"]], on="run")
    means = merged.groupby(["hidden_size", "kind", "epoch"]).valid_loss.mean()
    sizes = sorted(table.hidden_size.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(13, 3.9), sharey=True)
    for ax, h in zip(axes, sizes):
        ends = []
        for kind in kinds:
            curve = means[h, kind]
            ax.plot(curve.index, curve.values, color=KIND_COLORS[kind], linewidth=2, marker="o", markersize=3.5,
                    zorder=3)
            ends.append((curve.index[-1], curve.values[-1], f"{curve.values[-1]:.3f}", KIND_COLORS[kind]))
        ax.set_xticks(sorted(merged.epoch.unique()))
        ax.set_xlim(0.7, merged.epoch.max() + 0.9)
        _style(ax, f"h = {h}", "epoch", "validation loss" if ax is axes[0] else None)
        _name_ends(ax, ends, min_gap=0.05)
    handles = [plt.Line2D([], [], color=KIND_COLORS[k], linewidth=2, label=KIND_LABELS[k]) for k in kinds]
    axes[-1].legend(handles=handles, frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper right")
    _headline(fig, "All three models are still improving at epoch 5, and their order never changes",
              sub=f"Validation loss after each epoch, mean of {table.seed.nunique()} seeds; final values at the right.",
              top=0.8)
    return fig


def plot_loss_by_position(table, positions):
    """Test loss by token position in the story, one panel per width, one line per model (mean of seeds)."""
    import matplotlib.pyplot as plt

    kinds = ["dense_active", "moe", "dense_full"]
    merged = positions.merge(table[["run", "kind", "hidden_size"]], on="run")
    merged["middle"] = (merged.start + merged.end) / 2
    means = merged.groupby(["hidden_size", "kind", "middle"]).loss.mean()
    sizes = sorted(table.hidden_size.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(13, 3.9), sharey=True)
    for ax, h in zip(axes, sizes):
        for kind in kinds:
            curve = means[h, kind]
            ax.plot(curve.index, curve.values, color=KIND_COLORS[kind], linewidth=2, zorder=3)
        _style(ax, f"h = {h}", "token position in the story", "test loss" if ax is axes[0] else None)
        ax.set_xlim(0, merged.end.max())
    handles = [plt.Line2D([], [], color=KIND_COLORS[k], linewidth=2, label=KIND_LABELS[k]) for k in kinds]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower right")
    _headline(fig, "Loss rises over the first 100 tokens for every model, and the gaps between the models hold along the whole story",
              sub="Test loss for tokens in each 32-token stretch of the story, mean of seeds. Openings such as "
                  "\"Once upon a time\" are easy to predict.", top=0.8)
    return fig


def plot_probe_heatmap(table, probes, kinds=("dense_active", "moe", "dense_full")):
    """Probe accuracy for every category (rows) and model at each width (columns), pooled over seeds. Colored
    around chance (50%): blue above, red below."""
    import matplotlib.pyplot as plt
    import pandas as pd

    merged = probes.merge(table[["run", "kind", "hidden_size"]], on="run")
    merged["correct"] = merged.accuracy * merged.n
    pooled = merged.groupby(["category", "hidden_size", "kind"], sort=False)[["correct", "n"]].sum()
    accuracy = (pooled.correct / pooled.n).unstack(["hidden_size", "kind"])
    sizes = sorted(table.hidden_size.unique())
    accuracy = accuracy.reindex(columns=pd.MultiIndex.from_product([sizes, list(kinds)]))
    items = merged.groupby("category", sort=False).n.first()
    short = {"dense_active": "active", "moe": "MoE", "dense_full": "full"}
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(accuracy) + 2.2))
    image = heatmap(ax, accuracy.to_numpy(), fmt="{:.0%}", center=0.5, flip=True,
                    rows=[f"{c}  (n = {items[c]})" for c in accuracy.index],
                    columns=[short[k] for _, k in accuracy.columns])
    for i in range(1, len(sizes)):
        ax.axvline(i * len(kinds) - 0.5, color=TEXT, linewidth=1.2)
    for i, h in enumerate(sizes):
        ax.annotate(f"h = {h}", ((i + 0.5) * len(kinds) - 0.5, -0.5), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=9.5, color=TEXT, fontweight="bold", annotation_clip=False)
    _colorbar(fig, image, ax, "accuracy (50% = chance)", fmt="percent")
    _headline(fig, "Wider models do better on recall and facts, but within a width the ranking changes from probe "
                   "to probe; all are below chance on agreement",
              sub="Share of items where the model prefers the right continuation, pooled over seeds. "
                  "Blue = above chance, red = below.", top=0.8)
    return fig


# ---------------------------------------------------------------------------------------------------
# Design-choice figures (notebooks/02.DesignChoices.ipynb)


def _lines(ax, table, x, series, y="test_loss", label="{}", min_gap=None, marker="o"):
    """Seed-mean lines of y against x, one per value of `series` (orange ramp), named at their right ends."""
    values = sorted(table[series].dropna().unique())
    colors = _ordinal(len(values))
    xs_all, ends = [], []
    for value, color in zip(values, colors):
        means = table[table[series] == value].groupby(x)[y].mean().sort_index()
        ax.plot(means.index, means.values, color=color, linewidth=2, marker=marker, markersize=4, zorder=3)
        xs_all.append(list(means.index))
        ends.append((means.index[-1], means.values[-1], label.format(value), color))
    return ends


def plot_seed_offsets(spread):
    """Seed 0 minus seed 1 for every setting with both seeds: one dot per setting, sorted."""
    import matplotlib.pyplot as plt

    values = spread.s0_minus_s1.dropna().sort_values().reset_index(drop=True)
    worse = (values > 0).mean()
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axhline(0, color=TEXT_2, linewidth=1, zorder=2)
    ax.scatter(range(len(values)), values, s=26, color=[TEXT_2 if v > 0 else MUTED for v in values],
               linewidths=0, zorder=3)
    ax.annotate("seed 0 worse", (0, values.max()), xytext=(2, 0), textcoords="offset points", fontsize=8.5,
                color=TEXT_2, va="top")
    ax.annotate("seed 1 worse", (len(values) - 1, min(values.min(), -0.004)), ha="right", fontsize=8.5,
                color=MUTED, va="center")
    ax.set_xticks([])
    _style(ax, f"Seed 0 minus seed 1, one dot per setting ({len(values)} settings, sorted)", None,
           "test loss difference")
    _headline(fig, f"Seed 0 scores worse than seed 1 in {worse:.0%} of settings, so settings are compared "
                   "within a seed", top=0.86)
    return fig


def plot_k_sweep(uniform, max_experts=16, fitted=None):
    """Test loss against the share of experts a token uses (k / E), one line per expert count. Since every
    expert is 1/E of the feed-forward, k / E is also the share of the feed-forward a token uses (its compute):
    points above each other use the same compute with different numbers of experts.

    fitted: compute_fit's fitted values (a Series indexed like uniform); drawn dashed, as seed means, so the
    reader sees where the two-term fit tracks the data and where it misses."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.4))
    shown = uniform[(uniform.experts > 0) & (uniform.experts <= max_experts)]
    ends = _lines(ax, shown, "k_over_E", "experts", label="E = {}")
    if fitted is not None:
        values = sorted(shown.experts.unique())
        for value, color in zip(values, _ordinal(len(values))):
            part = shown[shown.experts == value]
            line = fitted.loc[part.index].groupby(part.k_over_E).mean().sort_index()
            ax.plot(line.index, line.values, color=color, linewidth=1.2, linestyle=(0, (3, 2)), alpha=0.5, zorder=2)
        ax.plot([], [], color=TEXT_2, linewidth=1.2, linestyle=(0, (3, 2)), label="fit: log2(active) + log2(E) + seed")
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper center")
    ax.set_xlim(0, 1.12)
    _percent(ax.xaxis)
    _style(ax, None, "share of the experts each token uses (k / E) = share of the feed-forward it uses",
           "test loss (lower is better)")
    _name_ends(ax, ends, min_gap=0.0045)
    _headline(fig, "Loss falls until a token uses about half the experts; past that, fewer experts do better",
              sub="Each line is one expert count E, from k = 2 up to k = E (E = 2 is a single point); "
                  "each point is the mean of its seeds." + (" Dashed: the fitted trend." if fitted is not None else ""),
              top=0.85)
    return fig


def plot_more_experts(more):
    """At k = 2: test loss (left) and the share of experts that are dead (right) against expert count."""
    import matplotlib.pyplot as plt

    means = more.groupby("experts").agg(test_loss=("test_loss", "mean"), dead=("dead_experts", "mean"))
    means["dead_share"] = means.dead / (8 * means.index)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.8))
    xs = list(means.index)
    left.plot(xs, means.test_loss, color=MOE, linewidth=2, marker="o", markersize=5, zorder=3)
    for x, y in zip(xs, means.test_loss):
        left.annotate(f"{y:.3f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8,
                      color=TEXT_2)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.minorticks_off()
        ax.set_xticks(xs, [str(x) for x in xs])
    _style(left, "Test loss (mean of seeds)", "experts per layer E (log scale)", "test loss (lower is better)")
    left.set_ylim(means.test_loss.min() - 0.02, means.test_loss.max() + 0.03)
    right.bar(xs, means.dead_share, width=[x * 0.45 for x in xs], color=MOE, zorder=3)
    for x, share, dead in zip(xs, means.dead_share, means.dead):
        right.annotate(f"{share:.0%}\n({dead:g} of {8 * x})", (x, share), xytext=(0, 4), textcoords="offset points",
                       ha="center", fontsize=8, color=TEXT_2)
    right.set_ylim(0, max(means.dead_share.max() * 1.35, 0.1))
    _percent(right.yaxis)
    _style(right, "Dead experts (under a tenth of an even share)", "experts per layer E (log scale)",
           "share of all experts")
    right.grid(False, axis="x")
    _headline(fig, "With k = 2, every doubling of experts costs loss, and more of them go unused", top=0.87)
    return fig


def plot_output_scale(scale):
    """The MoE layer's output size as a fraction of one expert's, for models that use every expert (k = E),
    between two references: 1 (every expert's output points the same way) and 1 / sqrt(E) (what averaging E
    unrelated outputs of equal size with equal weights gives)."""
    import math

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    labels = [f"E = {e}" for e in scale.index]
    ax.barh(labels, scale["layer / expert"], color=MOE, height=0.55, zorder=3)
    for y, (e, value) in enumerate(scale["layer / expert"].items()):
        ax.annotate(f"{value:.2f}", (value, y), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TEXT, fontweight="bold")
        floor = 1 / math.sqrt(e)
        ax.plot([floor, floor], [y - 0.36, y + 0.36], color=TEXT, linewidth=2, zorder=4)
        ax.annotate(f"1/√{e} = {floor:.2f}", (floor, y + 0.36), xytext=(0, -1), textcoords="offset points",
                    ha="center", va="top", fontsize=7.5, color=TEXT_2, annotation_clip=False,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"))
    ax.axvline(1, color=TEXT_2, linewidth=1, zorder=2)
    ax.annotate("one expert's output\n(all experts aligned)", (1, len(scale) - 0.5), xytext=(-4, 0),
                textcoords="offset points", ha="right", va="bottom", fontsize=8, color=TEXT_2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    _style(ax, "Size of the layer's output relative to one expert's (k = E, mean over layers)", None)
    ax.grid(False, axis="y")
    _headline(fig, "With every expert on, the layer averages its experts, so its output shrinks as experts are added",
              sub="Black ticks: 1/√E, the size of an equal-weight average of E unrelated outputs. The bars sit between "
                  "that and 1, so the experts partly agree.", top=0.8)
    return fig


def plot_balancing(lb):
    """Three panels. Left: each seed's test loss minus the same seed without balancing, against alpha (the seeds
    run at alpha = 0). Middle: alpha = 1 against alpha = 0.01, paired by seed, for every seed run at both.
    Right: evenness (moe.dynamics.evenness, mean of layers) against alpha. Symlog x so that alpha = 0 sits on
    the axis."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    base = lb[lb.alpha == 0].set_index("seed").test_loss
    paired_runs = lb[lb.seed.isin(base.index)].assign(change=lambda d: d.test_loss - d.seed.map(base))
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 4.1), gridspec_kw={"width_ratios": [1.15, 0.75, 1]})
    seeds = sorted(paired_runs.seed.unique())
    shades = [TEXT_2, MUTED, TEXT, "#8c8c8c", "#4d4d4d"]
    ends = []
    for seed, color in zip(seeds, shades):
        rows = paired_runs[paired_runs.seed == seed].sort_values("alpha")
        left.plot(rows.alpha, rows.change, color=color, linewidth=1.8, marker="o", markersize=4, zorder=3)
        ends.append((rows.alpha.iloc[-1], rows.change.iloc[-1], f"seed {seed}", color))
    left.axhline(0, color=TEXT_2, linewidth=1, zorder=2)
    left.annotate("no balancing", (0, 0), xytext=(4, 4), textcoords="offset points", fontsize=8, color=TEXT_2)

    pair = lb[lb.alpha.isin([0.01, 1.0])].pivot_table(index="seed", columns="alpha", values="test_loss").dropna()
    seed_ends = []
    for seed, (low, high) in pair[[0.01, 1.0]].iterrows():
        better = high < low
        middle.plot([0, 1], [low, high], color=MOE if better else MUTED, linewidth=1.6, marker="o", markersize=5,
                    zorder=3)
        seed_ends.append((1, high, f"seed {seed}", TEXT_2))
    means = pair.mean()
    change = (pair[1.0] - pair[0.01])
    middle.plot([0, 1], [means[0.01], means[1.0]], color=TEXT, linewidth=3, zorder=4, solid_capstyle="round")
    middle.annotate(f"mean {means[0.01]:.3f}", (0, means[0.01]), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=TEXT, fontweight="bold")
    middle.annotate(f"mean {means[1.0]:.3f}", (1, means[1.0]), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=TEXT, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.92))
    middle.set_xticks([0, 1], ["α = 0.01", "α = 1"])
    middle.set_xlim(-0.75, 1.55)
    middle.set_ylim(pair.min().min() - 0.004, pair.max().max() + 0.004)
    _name_ends(middle, seed_ends, min_gap=0.0028)
    _style(middle, f"α = 1 vs. α = 0.01, {len(pair)} seeds", None, "test loss")
    middle.grid(False, axis="x")

    evenness = lb.groupby("alpha").evenness.mean()
    right.plot(evenness.index, evenness.values, color=MOE, linewidth=2, marker="o", markersize=5, zorder=3)
    dead = lb.groupby("alpha").dead_experts.mean()
    for a, e in evenness.items():
        if dead[a] > 0:
            right.annotate(f"{dead[a]:g} of {8 * int(lb.experts.max())} dead", (a, e), xytext=(0, -14), textcoords="offset points", ha="left" if a == 0 else "center",
                           fontsize=8, color=TEXT_2)
    right.set_ylim(min(evenness.min() - 0.08, 0.6), 1.04)
    alphas = sorted(lb.alpha.unique())
    for ax in (left, right):
        ax.set_xscale("symlog", linthresh=0.001)
        ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(-0.0003, 3)
    _style(left, "Change vs. the same seed without balancing", "balancing strength α",
           "test loss change (below 0 = better)")
    _name_ends(left, ends)
    _style(right, "Evenness (1 = every expert used equally)", "balancing strength α", "evenness")
    _headline(fig, f"Balancing lowers the loss at every strength, and the strongest is best: α = 1 beats α = 0.01 "
                   f"in {(change < 0).sum()} of {len(change)} seeds (mean {change.mean():+.3f})",
              sub="8 experts, k = 2. Middle: orange = α = 1 better for that seed; the black line is the mean.",
              top=0.84)
    return fig


def plot_layouts(layouts, baseline="4-4-4-4-4-4-4-4", order=None):
    """For each expert layout: a strip of 8 layers (dark = 8 experts, light = 4), then the change in test loss
    against the uniform layout trained with the same seed, one column per balancing setting. Bars are the
    mean over seeds; ticks are the individual seeds."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    diffs = paired(layouts, baseline)
    alphas = sorted(diffs.alpha.unique())
    shapes = order or sorted(diffs["shape"].unique())
    shapes = [s for s in shapes if s != baseline and s in set(diffs["shape"])]
    fig, axes = plt.subplots(1, 1 + len(alphas), figsize=(4 + 3.6 * len(alphas), 0.42 * len(shapes) + 1.9),
                             gridspec_kw={"width_ratios": [0.75] + [1] * len(alphas)}, sharey=True)
    glyph, columns = axes[0], axes[1:]
    for y, shape in enumerate(shapes):
        for layer, e in enumerate(shape.split("-")):
            glyph.add_patch(Rectangle((layer + 0.08, y - 0.32), 0.84, 0.64,
                                      color=MOE if e == "8" else "#f6d5c0", linewidth=0))
    glyph.set_xlim(0, 8)
    glyph.set_ylim(len(shapes) - 0.5, -0.9)
    glyph.set_xticks([0.5, 7.5], ["layer 0", "layer 7"])
    glyph.set_yticks([])
    for side in glyph.spines.values():
        side.set_visible(False)
    glyph.tick_params(length=0, labelsize=8, colors=TEXT_2)
    glyph.set_title("Where the 8-expert layers are", loc="left", fontsize=10, color=TEXT)
    glyph.annotate("8 experts", (0.1, -0.75), fontsize=8, color=MOE, fontweight="bold")
    glyph.annotate("4 experts", (3.2, -0.75), fontsize=8, color="#d9a07c", fontweight="bold")
    span = max(abs(diffs.difference.min()), abs(diffs.difference.max())) * 1.25
    for ax, alpha in zip(columns, alphas):
        part = diffs[diffs.alpha == alpha]
        for y, shape in enumerate(shapes):
            rows = part[part["shape"] == shape]
            if rows.empty:
                ax.annotate("not run", (0, y), ha="center", va="center", fontsize=7.5, color=MUTED)
                continue
            mean = rows.difference.mean()
            ax.barh(y, mean, height=0.6, color=MOE if mean > 0.01 else MUTED, zorder=3)
            ax.scatter(rows.difference, [y] * len(rows), marker="|", s=120, color=TEXT, linewidths=1.2, zorder=4)
            edge = max(rows.difference.max(), mean) if mean >= 0 else min(rows.difference.min(), mean)
            ax.annotate(f"{mean:+.3f}", (edge, y), xytext=(6 if mean >= 0 else -6, 0), textcoords="offset points",
                        ha="left" if mean >= 0 else "right", va="center", fontsize=7.5, color=TEXT)
        ax.axvline(0, color=TEXT_2, linewidth=1, zorder=2)
        ax.set_xlim(-span, span)
        _style(ax, "no balancing" if alpha == 0 else f"balancing α = {alpha:g}",
               "test loss change vs. 4 experts everywhere")
        ax.grid(False, axis="y")
    _headline(fig, "Extra experts hurt most in the first layers and cost nothing in the middle",
              sub="Right of 0 = worse than 4 experts in every layer, trained with the same seed. "
                  "Bar = mean of seeds (orange: worse by more than 0.01), | = each seed.",
              top=1 - 1.0 / (0.42 * len(shapes) + 1.9))
    return fig


def output_scale(experts=(4, 8, 16), documents=64, seed=0):
    """For the k = E runs: the mean size (L2 norm per token) of each MoE layer's output, of one expert's output,
    their ratio, and the largest router weight, averaged over the 8 layers and `documents` validation stories."""
    import pandas as pd
    import torch
    from moe.models import load_run as load_model_run
    from moe.routing import encode, load_documents

    docs = load_documents("TinyStories-valid", documents)
    rows = []
    for E in experts:
        model, tokenizer, _ = load_model_run(f"runs/pt_moe_{'-'.join([str(E)] * 8)}_k{E}_lr0.001_bs64_n320000_lb0_s{seed}")
        batch = encode(docs, tokenizer)
        real = batch.attention_mask.bool()
        sizes = []

        def measure(mixture, inputs, output):
            x = inputs[0]
            _, weights, _ = mixture.router(x)
            one_expert = torch.stack([expert(x) for expert in mixture.experts], 2)[real].norm(dim=-1).mean()
            sizes.append((output[real].norm(dim=-1).mean().item(), one_expert.item(),
                          weights[real].max(-1).values.mean().item()))

        hooks = [block.mlp.register_forward_hook(measure) for block in model.transformer.h]
        with torch.no_grad():
            model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
        for hook in hooks:
            hook.remove()
        layer_out, expert_out, top_weight = (sum(values) / len(values) for values in zip(*sizes))
        rows.append({"experts": E, "layer output": layer_out, "one expert's output": expert_out,
                     "layer / expert": layer_out / expert_out, "largest router weight": top_weight})
    return pd.DataFrame(rows).set_index("experts")


# ---------------------------------------------------------------------------------------------------
# A closer look (notebooks/02.DesignChoices.ipynb)


def plot_start_loss(table, dense_start, vocabulary=50257):
    """Validation loss before any training: the pretrained dense model, guessing uniformly over the vocabulary,
    and every pretrained MoE (one tick per run)."""
    import math

    import matplotlib.pyplot as plt
    import numpy as np

    start = start_loss(table).dropna()
    guess = math.log(vocabulary)
    fig, ax = plt.subplots(figsize=(11, 2.9))
    rows = [("pretrained dense model", [dense_start], TEXT), ("guessing a random word", [guess], MUTED),
            (f"pretrained MoE ({len(start)} runs)", list(start), MOE)]
    for y, (label, values, color) in enumerate(rows):
        if len(values) == 1:
            ax.scatter(values, [y], s=90, color=color, zorder=3)
            ax.annotate(f"{values[0]:.2f}", (values[0], y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9, color=TEXT)
        else:
            ax.scatter(values, np.full(len(values), y), marker="|", s=300, color=color, alpha=0.6, zorder=3)
            ax.annotate(f"{min(values):.2f} to {max(values):.2f}", ((min(values) + max(values)) / 2, y),
                        xytext=(0, 13), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.set_xlim(0, max(start.max(), guess) * 1.08)
    _style(ax, None, "validation loss at step 0 (before any training)")
    ax.grid(False, axis="y")
    _headline(fig, "Before training, every pretrained MoE predicts worse than guessing a random word",
              sub="Its experts start from scratch, so the backbone's outputs pass through untrained feed-forward "
                  "layers.", top=0.76)
    return fig


def plot_coverage(cover):
    """One row of squares per study, one square per config, ordered by seed: filled = finished, hollow = still
    to run."""
    import matplotlib.pyplot as plt

    studies = list(cover.groupby("study").size().sort_values(ascending=False).index)
    widest = cover.groupby("study").size().max()
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(studies) + 1.6))
    for y, study in enumerate(studies):
        part = cover[cover.study == study].sort_values(["seed", "config"])
        for x, (done, seed) in enumerate(zip(part.done, part.seed)):
            ax.add_patch(plt.Rectangle((x + 0.1, y - 0.32), 0.8, 0.64, linewidth=1.2,
                                       facecolor=MOE if done else "white", edgecolor=MOE if done else MUTED))
        ax.annotate(f"{part.done.sum()} of {len(part)}", (len(part), y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT if part.done.all() else TEXT_2,
                    fontweight="bold" if part.done.all() else "normal")
    ax.set_xlim(0, widest + 6)
    ax.set_ylim(len(studies) - 0.5, -0.5)
    ax.set_yticks(range(len(studies)), studies, fontsize=9)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, colors=TEXT_2)
    done = cover.done.sum()
    _headline(fig, f"{done} of {len(cover)} configs have finished; the output-scale test and the fair baselines "
                   "have not started",
              sub="One square per config, ordered by seed. Filled: results.json exists. Hollow: still to run.",
              top=0.78)
    return fig


def plot_k_heatmaps(ks, headline=None):
    """Two heatmaps, k (rows) by expert count (columns): test loss (darker = lower, i.e. better) and evenness."""
    import matplotlib.pyplot as plt

    means = ks.groupby(["top_k", "experts"]).agg(test_loss=("test_loss", "mean"), evenness=("evenness", "mean"))
    loss = means.test_loss.unstack("experts")
    even = means.evenness.unstack("experts")
    even = even.where(even.index.values[:, None] < even.columns.values[None, :])  # k = E makes no choice
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    rows = [f"k = {k}" for k in loss.index]
    image = heatmap(axes[0], loss, fmt="{:.3f}", reverse=True, rows=rows, columns=[f"E = {e}" for e in loss.columns],
                    title="Test loss (darker = lower)", fontsize=8)
    _colorbar(fig, image, axes[0], "test loss")
    image = heatmap(axes[1], even, fmt="{:.2f}", vmin=0.5, vmax=1, rows=[""] * len(rows),
                    columns=[f"E = {e}" for e in even.columns], title="Evenness at the end", fontsize=8)
    _colorbar(fig, image, axes[1], "evenness")
    best = loss.stack().idxmin()
    _headline(fig, headline or f"The lowest test loss is k = {best[0]} of E = {best[1]}",
              sub="Mean of seeds, no balancing. A dash: not a valid setting (k > E) or no choice to measure (k = E).",
              top=0.86)
    return fig


def plot_sweep_curves(more):
    """Validation loss after every epoch for each expert count at k = 2 (mean of seeds), orange ramp."""
    import matplotlib.pyplot as plt

    epochs = curves(more).merge(more[["run", "experts"]], on="run")
    means = epochs.groupby(["experts", "epoch"]).valid_loss.mean()
    counts = sorted(more.experts.unique())
    fig, ax = plt.subplots(figsize=(10, 4))
    ys = []
    for count, color in zip(counts, _ordinal(len(counts))):
        curve = means[count]
        ax.plot(curve.index, curve.values, color=color, linewidth=2, marker="o", markersize=4, zorder=3)
        ys.append(list(curve.values))
    xs = sorted(epochs.epoch.unique())
    ax.set_xticks(xs)
    ax.set_xlim(xs[0] - 0.2, xs[-1] + 0.8)
    _style(ax, None, "epoch", "validation loss")
    _label_ends(ax, xs, ys, [f"E = {c}  ({ys[i][-1]:.3f})" for i, c in enumerate(counts)], min_gap=0.012)
    first = [y[0] for y in ys]
    last = [y[-1] for y in ys]
    _headline(fig, f"The cost of more experts appears in the first epoch and narrows only a little "
                   f"({max(first) - min(first):.3f} after one epoch, {max(last) - min(last):.3f} after five)",
              sub="k = 2, no balancing, mean of seeds; the spread is between the best and worst expert count.",
              top=0.83)
    return fig


def plot_layout_heatmap(diff, order):
    """Every layout's test loss minus 4 experts everywhere, for each balancing setting and seed. Blue = better
    than the baseline, red = worse."""
    import matplotlib.pyplot as plt

    grid = diff.pivot_table(index="shape", columns=["alpha", "seed"], values="difference")
    grid = grid.reindex([s for s in order if s in grid.index])
    grid = grid[[c for c in grid.columns if grid[c].notna().any()]]
    columns = [f"α = {a:g}\nseed {s}" for a, s in grid.columns]
    fig, ax = plt.subplots(figsize=(10, 0.44 * len(grid) + 2.2))
    image = heatmap(ax, grid, fmt="{:+.3f}", center=0, rows=list(grid.index), columns=columns, fontsize=8)
    alphas = [a for a, _ in grid.columns]
    for i in range(1, len(alphas)):
        if alphas[i] != alphas[i - 1]:
            ax.axvline(i - 0.5, color=TEXT, linewidth=1.2)
    _colorbar(fig, image, ax, "test loss minus 4-4-4-4-4-4-4-4 (same seed)")
    _headline(fig, "Eight experts in the first layers cost loss in every seed and setting; in the middle they "
                   "are free",
              sub="Each cell: the layout's test loss minus the 4-experts-everywhere run with the same seed and "
                  "balancing. Blue = better, red = worse.", top=0.84)
    return fig


def plot_probes_vs_loss(table, probes):
    """Probe accuracy (reasoning and knowledge, pooled over categories) against test loss, one dot per run."""
    import matplotlib.pyplot as plt
    import numpy as np

    grouped = probes.assign(correct=probes.accuracy * probes.n).groupby(["run", "group"])[["correct", "n"]].sum()
    accuracy = (grouped.correct / grouped.n).unstack("group")
    joined = table.set_index("run").join(accuracy, how="inner")
    groups = [g for g in ("reasoning", "knowledge") if g in joined]
    fig, axes = plt.subplots(1, len(groups), figsize=(11, 4), sharex=True)
    for ax, group in zip(np.atleast_1d(axes), groups):
        ax.scatter(joined.test_loss, joined[group], s=22, color=MOE, alpha=0.7, linewidths=0, zorder=3)
        slope, intercept = np.polyfit(joined.test_loss, joined[group], 1)
        xs = np.array([joined.test_loss.min(), joined.test_loss.max()])
        ax.plot(xs, slope * xs + intercept, color=TEXT_2, linewidth=1.2, linestyle="--", zorder=2)
        r = joined.test_loss.corr(joined[group])
        n = int(probes[probes.group == group].groupby("run").n.sum().median())
        ax.annotate(f"r = {r:+.2f}", (0.97, 0.94), xycoords="axes fraction", ha="right", va="top", fontsize=10,
                    color=TEXT, fontweight="bold")
        _percent(ax.yaxis)
        _style(ax, f"{group.capitalize()} probes (about {n} items per run)", "test loss",
               "accuracy" if ax is np.atleast_1d(axes)[0] else None)
    _headline(fig, "Probe accuracy does not follow test loss across the design-choice runs",
              sub=f"One dot per pretrained run ({len(joined)}); dashed: least-squares line. A lower loss should mean "
                  "a higher accuracy, i.e. a negative r.", top=0.82)
    return fig
