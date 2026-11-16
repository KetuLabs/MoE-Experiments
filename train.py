"""Training and evaluation loops, metrics CSV and checkpoints."""

import csv
import math
import os
import time

import torch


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


def train(model, train_loader, valid_loader, device, epochs=30, lr=0.001, run_dir=None, resume=False, config=None,
          log_every=10):
    """Train for `epochs` epochs and return the per-epoch history (the model is trained in place).

    run_dir (optional): writes config.json, metrics.csv (after every epoch),
    checkpoints/last.pt (model + optimizer, for resuming) and checkpoints/best.pt
    (lowest validation loss so far).
    resume: continue from run_dir/checkpoints/last.pt if it exists.
    log_every: print a progress line every `log_every` batches (None/0 = only one line per epoch).
    Plain prints (no progress bar) so `tail -f` on a Slurm log shows where the run is.
    """
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    start_epoch, history = prepare_run(run_dir, model, optimizer, device, resume, config)
    best_valid = min((row["valid_loss"] for row in history), default=math.inf)

    n_batches = len(train_loader)
    for epoch in range(start_epoch, epochs):
        # evaluate() switches to eval mode, so switch back every epoch.
        model.train()
        batched_loss = []
        start_time = time.perf_counter()
        for i, batch in enumerate(train_loader, 1):
            # Forward and backward pass. Passing labels to the model computes the loss.
            optimizer.zero_grad()
            outputs = model(**to_device(batch, device))
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            batched_loss.append(loss.item())

            del outputs
            del loss

            if log_every and i % log_every == 0:
                recent = sum(batched_loss[-log_every:]) / log_every       # loss over the last log_every batches
                per_batch = (time.perf_counter() - start_time) / i       # average over the epoch so far
                epoch_min = per_batch * n_batches / 60                   # estimated time for the whole epoch
                print(f"epoch {epoch + 1}/{epochs}  batch {i}/{n_batches}  loss {recent:.3f}  "
                      f"{per_batch * 1000:.0f} ms/batch  epoch eta {epoch_min:.1f} min", flush=True)

        elapsed = time.perf_counter() - start_time

        train_loss = sum(batched_loss) / len(batched_loss)
        valid_loss = evaluate(model, valid_loader, device)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "valid_loss": valid_loss, "time_s": elapsed})

        print(f"epoch {epoch + 1}/{epochs} done  train {train_loss:.4f}  valid {valid_loss:.4f}  "
              f"time {elapsed / 60:.1f} min", flush=True)

        if run_dir is not None:
            write_metrics(history, os.path.join(run_dir, "metrics.csv"))
            save_checkpoint(os.path.join(run_dir, "checkpoints", "last.pt"), model, optimizer, epoch + 1, history)
            if valid_loss < best_valid:
                best_valid = valid_loss
                save_checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"), model, epoch=epoch + 1)

    return history
