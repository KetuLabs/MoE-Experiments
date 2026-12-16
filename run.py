"""Train one experiment described by a config file (what the sbatch job runs).

    python run.py --config configs/smoke.json              # train (resumes if the run already has a checkpoint)
    python run.py --config configs/smoke.json --tokenize   # only build the tokenized dataset, then exit

The config JSON only needs the fields that differ from RunConfig's defaults (moe/config.py).
Outputs go to cfg.run_dir(): config.json, provenance.json, metrics.csv, checkpoints/, results.json,
probes.json.
"""

import argparse
import json
import math
import os
import shutil

from moe.config import RunConfig
from moe.dataset import get_tokenizer, loaders_for, tokenize_and_save
from moe.model import parameter_counts
from moe.models import build_model, generate, get_device
from moe.probes import probe_model, save as save_probes
from moe.runner import git_state, load_checkpoint, score, set_seed, train


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to a RunConfig JSON file")
    parser.add_argument("--tokenize", action="store_true", help="tokenize the dataset to cfg.tokenized_path and exit")
    parser.add_argument("--no-resume", action="store_true", help="start over even if the run folder has a checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = RunConfig.load(args.config)
    tokenizer = get_tokenizer(cfg.tokenizer_name)

    if args.tokenize:
        if os.path.exists(cfg.tokenized_path):
            print(f"Tokenized data already at {cfg.tokenized_path}")
            return
        print(f"Tokenizing {cfg.dataset_name} with {cfg.num_proc} processes -> {cfg.tokenized_path}", flush=True)
        # Built next to its final place and renamed when complete, so a job that dies half-way leaves no
        # folder that looks like finished data.
        building = cfg.tokenized_path + ".building"
        shutil.rmtree(building, ignore_errors=True)
        tokenize_and_save(cfg.dataset_name, tokenizer, cfg.max_length, building, cfg.num_proc)
        os.rename(building, cfg.tokenized_path)
        return

    if not os.path.exists(cfg.tokenized_path):
        raise SystemExit(
            f"No tokenized data at {cfg.tokenized_path}.\n"
            f"Build it first: python run.py --config {args.config} --tokenize"
        )

    run_dir = cfg.run_dir()
    device = get_device()
    print(f"Run {run_dir} on {device}", flush=True)

    set_seed(cfg.seed)
    train_loader, valid_loader, test_loader = loaders_for(cfg, tokenizer)
    model = build_model(cfg).to(device)
    history = train(model, train_loader, valid_loader, device, cfg, run_dir=run_dir, resume=not args.no_resume)

    # Final numbers from the best checkpoint (lowest validation loss), on the held-out test split.
    # Only report test_loss for the final comparison table; tune on valid_loss.
    best = load_checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"), model, device=device)
    valid = score(model, valid_loader, device)
    test = score(model, test_loader, device)
    commit, dirty = git_state()
    results = {
        "best_epoch": best["epoch"],
        "best_valid_loss": valid["loss"],
        "test_loss": test["loss"],
        "test_perplexity": math.exp(test["loss"]),
        "valid_tokens": valid["tokens"],
        "test_tokens": test["tokens"],
        "load_entropy": valid["load_entropy"],
        "min_expert_share": valid["min_expert_share"],
        "expert_shares": valid["shares"],
        "parameters": parameter_counts(model),
        "steps": history[-1]["steps"],
        "tokens_seen": history[-1]["tokens_seen"],
        "train_time_s": sum(row["time_s"] for row in history),
        "git_commit": commit,
        "git_dirty": dirty,
    }
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({key: value for key, value in results.items() if key != "expert_shares"}, indent=2), flush=True)

    # Knowledge and reasoning probes plus test loss by position in the story (moe/probes.py), on the same
    # best checkpoint. Rerun on its own with: python -m moe.probes <run_dir>
    probes = {"run": os.path.basename(run_dir), **probe_model(model, tokenizer, device, test_loader)}
    save_probes(probes, run_dir)
    print("Probes:", json.dumps(probes["groups"]), flush=True)

    print("Sample:", generate(model, tokenizer, "Once upon a time", max_length=60), flush=True)


if __name__ == "__main__":
    main()
