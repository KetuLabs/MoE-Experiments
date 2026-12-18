"""Gather every finished run into one table: `python -m moe.collect [runs_root] [--out runs/runs.csv]`.

One row per run folder with a results.json: its config (only the fields that vary between the
runs found), results and parameter counts. Repeats of a configuration (same settings, different
seed) are averaged into mean and standard deviation in the second table.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

RESULT_COLUMNS = ("best_valid_loss", "test_loss", "load_entropy", "min_expert_share", "tokens_seen", "train_time_s")
PARAMETER_COLUMNS = ("total", "active", "non_embedding", "non_embedding_active")
IGNORED = {"name", "runs_root", "tokenized_path", "num_proc", "log_every", "eval_every"}


def load_runs(root):
    runs = []
    for results_path in sorted(Path(root).glob("*/results.json")):
        config = json.loads((results_path.parent / "config.json").read_text())
        results = json.loads(results_path.read_text())
        runs.append((results_path.parent.name, config, results))
    return runs


def table(runs):
    keys = sorted({key for _, config, _ in runs for key in config} - IGNORED)
    varying = [key for key in keys if len({json.dumps(config.get(key)) for _, config, _ in runs}) > 1]
    rows = []
    for name, config, results in runs:
        row = {"run": name, **{key: json.dumps(config.get(key)) if isinstance(config.get(key), list) else
                                config.get(key) for key in varying}}
        row.update({key: results.get(key) for key in RESULT_COLUMNS})
        row.update({f"params_{key}": results.get("parameters", {}).get(key) for key in PARAMETER_COLUMNS})
        row["git_commit"] = (results.get("git_commit") or "")[:10] + ("+dirty" if results.get("git_dirty") else "")
        rows.append(row)
    return varying, rows


def summarize(varying, rows):
    """Mean and standard deviation over seeds for each combination of the other varying settings."""
    group_keys = [key for key in varying if key != "seed"]
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    summary = []
    for values, members in groups.items():
        entry = dict(zip(group_keys, values), seeds=len(members))
        for key in ("best_valid_loss", "test_loss"):
            numbers = [row[key] for row in members if row[key] is not None]
            entry[f"{key}_mean"] = statistics.fmean(numbers) if numbers else None
            entry[f"{key}_std"] = statistics.stdev(numbers) if len(numbers) > 1 else None
        summary.append(entry)
    return summary


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default="runs")
    parser.add_argument("--out", default="runs/runs.csv", help="per-run table; the seed summary goes next to it")
    args = parser.parse_args()

    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"No finished runs (results.json) under {args.root}/")
    varying, rows = table(runs)
    write_csv(rows, args.out)
    summary_path = str(Path(args.out).with_name(Path(args.out).stem + "_by_config.csv"))
    write_csv(summarize(varying, rows), summary_path)
    print(f"{len(rows)} runs -> {args.out}, seed averages -> {summary_path}")


if __name__ == "__main__":
    main()
