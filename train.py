"""Training and evaluation loops, metrics CSV and checkpoints."""

import csv
import math
import os
import time

import torch
from tqdm import tqdm


def to_device(batch, device):
    """Move the collator's batch (input_ids, attention_mask, labels) onto the device."""
    return {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "labels": batch["labels"].to(device),
    }


@torch.no_grad()
def evaluate(model, loader, device):
    """Average loss over the loader. Forward pass only."""
    model.to(device)
    model.eval()

    batched_loss = []
    for batch in loader:
        # Passing labels to the model computes the (shifted) loss.
        outputs = model(**to_device(batch, device))
        loss = outputs.loss
        batched_loss.append(loss.item())

        del outputs
        del loss

    return sum(batched_loss) / len(batched_loss)


def save_checkpoint(path, model, optimizer=None, epoch=None, history=None):
    """Weights via state_dict (from_pretrained would drop the MoE layers), plus
    optimizer state and progress when resuming should be possible."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "history": history,
        },
        path,
    )


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    """Load weights into `model` (built with the same architecture first, e.g. models.build_model(cfg))."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and checkpoint["optimizer"] is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def write_metrics(history, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def prepare_run(run_dir, model, optimizer, device, resume=False, config=None):
    """Set up the run folder and, if resuming, restore model + optimizer from checkpoints/last.pt.

    Returns (start_epoch, history): (0, []) for a fresh run or when there is no run_dir.
    """
    if run_dir is None:
        return 0, []

    os.makedirs(run_dir, exist_ok=True)
    if config is not None:
        config.save(os.path.join(run_dir, "config.json"))

    last_path = os.path.join(run_dir, "checkpoints", "last.pt")
    if resume and os.path.exists(last_path):
        checkpoint = load_checkpoint(last_path, model, optimizer, device)
        print(f"Resumed from {last_path} after epoch {checkpoint['epoch']}")
        return checkpoint["epoch"], checkpoint["history"]

    return 0, []


def train(model, train_loader, valid_loader, device, epochs=30, lr=0.001, run_dir=None, resume=False, config=None):
    """Train for `epochs` epochs and return the per-epoch history (the model is trained in place).

    run_dir (optional): writes config.json, metrics.csv (after every epoch),
    checkpoints/last.pt (model + optimizer, for resuming) and checkpoints/best.pt
    (lowest validation loss so far).
    resume: continue from run_dir/checkpoints/last.pt if it exists.
    """
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    start_epoch, history = prepare_run(run_dir, model, optimizer, device, resume, config)
    best_valid = min((row["valid_loss"] for row in history), default=math.inf)

    pbar = tqdm(range(start_epoch, epochs), desc="Training", initial=start_epoch, total=epochs)
    for epoch in pbar:
        # evaluate() switches to eval mode, so switch back every epoch.
        model.train()
        batched_loss = []
        start_time = time.perf_counter()
        for batch in train_loader:
            # Forward and backward pass. Passing labels to the model computes the loss.
            optimizer.zero_grad()
            outputs = model(**to_device(batch, device))
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            batched_loss.append(loss.item())

            del outputs
            del loss

        elapsed = time.perf_counter() - start_time

        train_loss = sum(batched_loss) / len(batched_loss)
        valid_loss = evaluate(model, valid_loader, device)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "valid_loss": valid_loss, "time_s": elapsed})

        pbar.set_postfix(time=f"{elapsed:.0f}s", train=f"{train_loss:.2f}", valid=f"{valid_loss:.2f}")

        if run_dir is not None:
            write_metrics(history, os.path.join(run_dir, "metrics.csv"))
            save_checkpoint(os.path.join(run_dir, "checkpoints", "last.pt"), model, optimizer, epoch + 1, history)
            if valid_loss < best_valid:
                best_valid = valid_loss
                save_checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"), model, epoch=epoch + 1)

    return history
