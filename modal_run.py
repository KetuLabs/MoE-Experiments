"""Run MoE-Experiments configs in parallel on Modal GPUs.

One-time setup (after installing `modal` in your venv):
    .venv.nosync/bin/modal setup

Examples (run from repo root):
    # Preview what a preset will launch (free, no GPU)
    .venv.nosync/bin/modal run modal_run.py --batch recommended --dry-run

    # Launch 1 fast test run first (completes d=64 E=8, ~22 min, ~$0.85)
    .venv.nosync/bin/modal run modal_run.py --batch smoke

    # Finish d=64 (3 runs), or run the recommended 3-width batch (21 runs)
    .venv.nosync/bin/modal run modal_run.py --batch d64
    .venv.nosync/bin/modal run modal_run.py --batch recommended

    # Custom comma-separated configs or alternate GPU (e.g. L40S, A100-40GB, H100)
    .venv.nosync/bin/modal run modal_run.py --configs configs/capacity_scality/d128_dense_4x_s0.json --gpu A100-40GB

Finished result files (config.json, provenance.json, metrics.csv, steps.csv, results.json,
probes.json) are synced automatically into local `runs/<run_name>/`. Full checkpoints stay on
the Modal Volume (`moe-experiments-vol`) and can be fetched anytime via:
    .venv.nosync/bin/modal volume get moe-experiments-vol runs/<run_name>/checkpoints/best.pt
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent
VOLUME_NAME = "moe-experiments-vol"
SYNC_FILES = (
    "config.json",
    "provenance.json",
    "metrics.csv",
    "steps.csv",
    "results.json",
    "probes.json",
)

BATCHES: dict[str, list[str]] = {
    "smoke": [
        "configs/capacity_scality/d064_moe_8x_k2_s0.json",
    ],
    "d64": [
        "configs/capacity_scality/d064_moe_8x_k2_s0.json",
        "configs/capacity_scality/d064_moe_mid4_k2_s0.json",
        "configs/capacity_scality/d064_moe_mid4_k2_s1.json",
    ],
    "d128-core": [
        "configs/capacity_scality/d128_dense_2x_s0.json",
        "configs/capacity_scality/d128_dense_2x_s1.json",
        "configs/capacity_scality/d128_dense_3x_s0.json",
        "configs/capacity_scality/d128_dense_3x_s1.json",
        "configs/capacity_scality/d128_dense_4x_s0.json",
        "configs/capacity_scality/d128_dense_4x_s1.json",
        "configs/capacity_scality/d128_moe_4x_k2_s0.json",
        "configs/capacity_scality/d128_moe_4x_k2_s1.json",
        "configs/capacity_scality/d128_moe_mid2_k2_s0.json",
        "configs/capacity_scality/d128_moe_mid2_k2_s1.json",
        "configs/capacity_scality/d128_moe_8x_k2_s0.json",
        "configs/capacity_scality/d128_moe_8x_k2_s1.json",
    ],
    "d128-all": [
        "configs/capacity_scality/d128_dense_2x_s0.json",
        "configs/capacity_scality/d128_dense_2x_s1.json",
        "configs/capacity_scality/d128_dense_3x_s0.json",
        "configs/capacity_scality/d128_dense_3x_s1.json",
        "configs/capacity_scality/d128_dense_4x_s0.json",
        "configs/capacity_scality/d128_dense_4x_s1.json",
        "configs/capacity_scality/d128_moe_4x_k2_s0.json",
        "configs/capacity_scality/d128_moe_4x_k2_s1.json",
        "configs/capacity_scality/d128_moe_mid2_k2_s0.json",
        "configs/capacity_scality/d128_moe_mid2_k2_s1.json",
        "configs/capacity_scality/d128_moe_mid4_k2_s0.json",
        "configs/capacity_scality/d128_moe_mid4_k2_s1.json",
        "configs/capacity_scality/d128_moe_8x_k2_s0.json",
        "configs/capacity_scality/d128_moe_8x_k2_s1.json",
    ],
    "d256-s0": [
        "configs/capacity_scality/d256_dense_2x_s0.json",
        "configs/capacity_scality/d256_dense_3x_s0.json",
        "configs/capacity_scality/d256_dense_4x_s0.json",
        "configs/capacity_scality/d256_moe_4x_k2_s0.json",
        "configs/capacity_scality/d256_moe_mid2_k2_s0.json",
        "configs/capacity_scality/d256_moe_8x_k2_s0.json",
    ],
    "d256-core": [
        "configs/capacity_scality/d256_dense_2x_s0.json",
        "configs/capacity_scality/d256_dense_2x_s1.json",
        "configs/capacity_scality/d256_dense_3x_s0.json",
        "configs/capacity_scality/d256_dense_3x_s1.json",
        "configs/capacity_scality/d256_dense_4x_s0.json",
        "configs/capacity_scality/d256_dense_4x_s1.json",
        "configs/capacity_scality/d256_moe_4x_k2_s0.json",
        "configs/capacity_scality/d256_moe_4x_k2_s1.json",
        "configs/capacity_scality/d256_moe_mid2_k2_s0.json",
        "configs/capacity_scality/d256_moe_mid2_k2_s1.json",
        "configs/capacity_scality/d256_moe_8x_k2_s0.json",
        "configs/capacity_scality/d256_moe_8x_k2_s1.json",
    ],
    "d256-all": [
        "configs/capacity_scality/d256_dense_2x_s0.json",
        "configs/capacity_scality/d256_dense_2x_s1.json",
        "configs/capacity_scality/d256_dense_3x_s0.json",
        "configs/capacity_scality/d256_dense_3x_s1.json",
        "configs/capacity_scality/d256_dense_4x_s0.json",
        "configs/capacity_scality/d256_dense_4x_s1.json",
        "configs/capacity_scality/d256_moe_4x_k2_s0.json",
        "configs/capacity_scality/d256_moe_4x_k2_s1.json",
        "configs/capacity_scality/d256_moe_mid2_k2_s0.json",
        "configs/capacity_scality/d256_moe_mid2_k2_s1.json",
        "configs/capacity_scality/d256_moe_mid4_k2_s0.json",
        "configs/capacity_scality/d256_moe_mid4_k2_s1.json",
        "configs/capacity_scality/d256_moe_8x_k2_s0.json",
        "configs/capacity_scality/d256_moe_8x_k2_s1.json",
    ],
}
BATCHES["recommended"] = BATCHES["d64"] + BATCHES["d128-core"] + BATCHES["d256-s0"]

app = modal.App("moe-experiments")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .pip_install(
        "torch",
        "triton",
        "transformers",
        "tokenizers",
        "safetensors",
        "datasets",
        "huggingface_hub",
        "pyarrow",
        "numpy",
        "pandas",
        "matplotlib",
        "tqdm",
        "python-dotenv",
    )
    .env(
        {
            "SCRATCH": "/vol/scratch",
            "HF_HOME": "/vol/hf_cache",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(REPO_ROOT / "moe"), remote_path="/app/moe")
    .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
    .add_local_file(str(REPO_ROOT / "run.py"), remote_path="/app/run.py")
)


def _setup_container_dirs() -> None:
    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    os.makedirs("/vol/scratch", exist_ok=True)
    os.makedirs("/vol/hf_cache", exist_ok=True)
    os.makedirs("/vol/runs", exist_ok=True)
    runs_link = Path("/app/runs")
    if not runs_link.exists() and not runs_link.is_symlink():
        runs_link.symlink_to("/vol/runs")


@app.function(image=image, volumes={"/vol": vol}, cpu=8, memory=16384, timeout=1800)
def ensure_tokenized(config_rel: str) -> str:
    """Tokenize TinyStories once onto the shared Modal Volume (cheap CPU container)."""
    _setup_container_dirs()
    vol.reload()
    from moe.config import RunConfig

    cfg = RunConfig.load(config_rel)
    if os.path.exists(cfg.tokenized_path):
        print(f"[tokenize] Cache already ready at {cfg.tokenized_path}", flush=True)
        return cfg.tokenized_path

    print(f"[tokenize] Building tokenized dataset via {config_rel}...", flush=True)
    subprocess.run([sys.executable, "run.py", "--config", config_rel, "--tokenize"], check=True)
    vol.commit()
    print(f"[tokenize] Committed {cfg.tokenized_path} to Volume {VOLUME_NAME}", flush=True)
    return cfg.tokenized_path


@app.function(image=image, volumes={"/vol": vol}, gpu="A100-40GB", cpu=4, memory=16384, timeout=3 * 3600)
def train_one(config_rel: str, force: bool = False) -> dict:
    """Train one config on GPU, persist to Modal Volume, and return lightweight artifacts."""
    _setup_container_dirs()
    vol.reload()
    from moe.config import RunConfig

    cfg = RunConfig.load(config_rel)
    run_name = cfg.run_name()
    run_dir = Path("/vol/runs") / run_name
    results_file = run_dir / "results.json"

    if results_file.exists() and not force:
        print(f"[skip] {run_name} already finished on Volume; syncing results.", flush=True)
    else:
        cmd = [sys.executable, "run.py", "--config", config_rel]
        if force:
            cmd.append("--no-resume")
        print(f"[train] Starting {config_rel} -> {run_name}", flush=True)
        subprocess.run(cmd, check=True)
        vol.commit()

    payload = {}
    for fname in SYNC_FILES:
        fpath = run_dir / fname
        if fpath.exists():
            payload[fname] = fpath.read_bytes()

    results = json.loads(results_file.read_text())
    return {
        "config": config_rel,
        "run_name": run_name,
        "test_loss": results["test_loss"],
        "train_time_s": results.get("train_time_s", 0.0),
        "files": payload,
    }


def _resolve_configs(batch: str, configs: str) -> list[str]:
    if configs:
        selected = [c.strip() for c in configs.split(",") if c.strip()]
    elif batch:
        if batch not in BATCHES:
            raise SystemExit(f"Unknown --batch {batch!r}. Choose from: {', '.join(sorted(BATCHES))}")
        selected = list(BATCHES[batch])
    else:
        raise SystemExit(f"Pass --batch <{'|'.join(sorted(BATCHES))}> or --configs <csv paths>")

    missing_files = [c for c in selected if not (REPO_ROOT / c).exists()]
    if missing_files:
        raise SystemExit(f"Config file(s) not found: {missing_files}")
    return selected


@app.local_entrypoint()
def main(
    batch: str = "",
    configs: str = "",
    gpu: str = "A100-40GB",
    dry_run: bool = False,
    force: bool = False,
    detach_spawn: bool = False,
):
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from moe.config import RunConfig

    selected = _resolve_configs(batch, configs)
    to_run: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []

    for c in selected:
        cfg = RunConfig.load(str(REPO_ROOT / c))
        rname = cfg.run_name()
        local_res = REPO_ROOT / "runs" / rname / "results.json"
        if local_res.exists() and not force:
            skipped.append((c, rname))
        else:
            to_run.append((c, rname))

    print(f"Batch: {batch or '(custom)'} | GPU: {gpu} | Total: {len(selected)} | To run: {len(to_run)} | Already done locally: {len(skipped)}")
    for c, rname in skipped:
        print(f"  [DONE] {c} -> {rname}")
    for c, rname in to_run:
        print(f"  [RUN ] {c} -> {rname}")

    if dry_run:
        print("\nDry run complete (no Modal jobs launched).")
        return
    if not to_run:
        print("\nNothing to run—all selected configs already have local results.json.")
        return

    # 1. Tokenize once on cheap CPU before spinning up GPUs
    ensure_tokenized.remote(to_run[0][0])

    # 2. Fan out all missing runs in parallel on Modal GPUs
    runner = train_one.with_options(gpu=gpu) if gpu != "A100-40GB" else train_one
    config_list = [c for c, _ in to_run]
    force_list = [force] * len(config_list)

    if detach_spawn:
        print(f"\nSpawning {len(config_list)} detached run(s) on Modal ({gpu})...\n")
        for c, rname in to_run:
            call = runner.spawn(c, force)
            print(f"  [SPAWNED] {c} -> {rname}  (call_id={call.object_id})")
        print(
            "\nAll jobs queued on Modal. Safe to close/disconnect (ensure you ran with `modal run --detach`).\n"
            "When finished, pull results from Volume `moe-experiments-vol`."
        )
        return

    print(f"\nLaunching {len(config_list)} run(s) in parallel on Modal ({gpu})...\n")
    summaries = []
    for res in runner.map(config_list, force_list):
        out_dir = REPO_ROOT / "runs" / res["run_name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, data in res["files"].items():
            (out_dir / fname).write_bytes(data)
        summaries.append(res)
        print(f"  [SYNCED] {res['run_name']}  test_loss={res['test_loss']:.4f}  time={res['train_time_s']/60:.1f} min")

    print("\n=== Finished Summary ===")
    for res in summaries:
        print(f"  {res['run_name']:66s} test_loss={res['test_loss']:.4f} ({res['train_time_s']/60:.1f} min)")
    print("\nRun `.venv.nosync/bin/python -m moe.collect` to refresh runs/runs.csv.")
