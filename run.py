"""Train one experiment described by a config file (what the sbatch job runs).

    python run.py --config configs/dense.json              # train (resumes if the run already has a checkpoint)
    python run.py --config configs/dense.json --tokenize   # only build the tokenized dataset, then exit

The config JSON only needs the fields that differ from RunConfig's defaults.
Outputs go to cfg.run_dir(): config.json, metrics.csv, checkpoints/, results.json.
"""

import argparse
import json
import math
import os

from config import RunConfig
from data import get_dataloaders, get_tokenizer, tokenize_and_save
from models import build_model, generate, get_device
from train import evaluate, load_checkpoint, train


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
        tokenize_and_save(cfg.dataset_name, tokenizer, cfg.max_length, cfg.tokenized_path, cfg.seed, cfg.num_proc)
        return

    if not os.path.exists(cfg.tokenized_path):
        raise SystemExit(
            f"No tokenized data at {cfg.tokenized_path}.\n"
            f"Build it first: python run.py --config {args.config} --tokenize"
        )

    run_dir = cfg.run_dir()
    device = get_device()
    print(f"Run {run_dir} on {device}", flush=True)

    train_loader, valid_loader, test_loader = get_dataloaders(
        tokenizer, cfg.tokenized_path, cfg.batch_size, cfg.train_size, cfg.valid_size, cfg.seed
    )
    model = build_model(cfg).to(device)

    history = train(
        model, train_loader, valid_loader, device, cfg.epochs, cfg.lr,
        run_dir=run_dir, resume=not args.no_resume, config=cfg, log_every=cfg.log_every,
        load_balance_alpha=cfg.load_balance_alpha,
    )

    # Final numbers from the best checkpoint (lowest validation loss), on the held-out test split.
    best = load_checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"), model, device=device)
    test_loss = evaluate(model, test_loader, device)
    results = {
        "best_epoch": best["epoch"],
        "best_valid_loss": min(row["valid_loss"] for row in history),
        "test_loss": test_loss,
        "test_perplexity": math.exp(test_loss),
    }
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)

    print("Sample:", generate(model, tokenizer, "Once upon a time", max_length=60), flush=True)


if __name__ == "__main__":
    main()
