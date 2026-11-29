"""Score any model on the same validation and test stories as run.py, with the same code.

    python -m moe.score runs/moe_4-4-4-4-4-4-4-4_k2_lr0.001_s0      # a run.py run (its best.pt)
    python -m moe.score checkpoints/tinystories_moe.pt             # a notebook checkpoint (moe.model format)
    python -m moe.score hf:roneneldan/TinyStories-1M               # a dense model from the Hugging Face hub
    python -m moe.score --split test --out scores.json runs/* checkpoints/*.pt

The tokenized data and batch size come from --config (default: RunConfig's defaults), so every
target is scored on exactly the same tokens. Use this for the notebook checkpoints and the dense
baseline; their training losses are not comparable with run.py's.
"""

import argparse
import json
import os

from moe.config import RunConfig
from moe.dataset import get_tokenizer, loaders_for
from moe.model import load_checkpoint, parameter_counts
from moe.models import get_device, load_model, load_run
from moe.runner import score


def load_target(target):
    """A model from a run folder, a moe.model checkpoint, or hf:<name>."""
    if target.startswith("hf:"):
        return load_model(target.removeprefix("hf:"))
    if os.path.isdir(target):
        return load_run(target)[0]
    return load_checkpoint(target)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="+", help="run folders, .pt checkpoints, or hf:<model name>")
    parser.add_argument("--config", help="RunConfig JSON for the data and batch size (default: the defaults)")
    parser.add_argument("--split", choices=("valid", "test", "both"), default="valid")
    parser.add_argument("--out", help="also write the scores to this JSON file")
    args = parser.parse_args()

    cfg = RunConfig.load(args.config) if args.config else RunConfig()
    tokenizer = get_tokenizer(cfg.tokenizer_name)
    _, valid_loader, test_loader = loaders_for(cfg, tokenizer)
    loaders = {"valid": valid_loader, "test": test_loader}
    splits = ("valid", "test") if args.split == "both" else (args.split,)
    device = get_device()

    scores = {}
    for target in args.targets:
        model = load_target(target).to(device)
        entry = {"parameters": parameter_counts(model)}
        for split in splits:
            result = score(model, loaders[split], device)
            entry[split] = {key: result[key] for key in ("loss", "tokens", "load_entropy", "min_expert_share")}
            print(f"{target}  {split} loss {result['loss']:.4f}  ({result['tokens']:,} tokens)", flush=True)
        scores[target] = entry

    if args.out:
        with open(args.out, "w") as f:
            json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
