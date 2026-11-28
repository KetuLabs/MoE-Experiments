"""Training and evaluation loops, metrics CSV and checkpoints."""

import csv
import json
import math
import os
import time
from dataclasses import asdict

import torch

# Settings that define the model. Resuming a run whose saved config differs in any of
# these would load the wrong weights (e.g. a dense checkpoint into an MoE model).
MODEL_FIELDS = ("model_name", "tokenizer_name", "pretrained", "num_experts_per_layer", "top_k")


def to_device(batch, device):
    """Move the collator's batch (input_ids, attention_mask, labels) onto the device."""
    return {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "labels": batch["labels"].to(device),
    }


def is_cuda(device):
    return str(device).startswith("cuda")


def autocast(device):
    """bf16 mixed precision on CUDA: matrix multiplies run in bfloat16, while the loss and
    LayerNorms stay in float32. bf16 needs no gradient scaler. Does nothing on CPU/MPS."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda(device))


def setup_cuda(model, device):
    """CUDA only: compile the model and allow TF32 for the remaining float32 matrix multiplies.

    torch.compile merges the many small GPU operations into a few Triton kernels (needs the
    `triton` package); the first steps are slow while it compiles. model.compile() compiles in
    place, so state_dict keys (and therefore checkpoints) stay the same as without it.
    """
    if not is_cuda(device):
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    # Training, evaluation (no_grad) and each padded length (data.py) are separate compiled
    # versions; the default limit of 8 is too low for all of them.
    torch._dynamo.config.recompile_limit = 32
    model.compile()


def track_balance(model):
    """Hook every MoE router to record a Switch-Transformer load-balancing loss per layer.

    Same loss as Ketu's _track_balance (cuda-optimizations, moe/packed_train.py), without Triton.
    Each layer's value is E * sum_e(share of token choices routed to e * mean router probability
    of e): 1 when tokens are spread evenly, larger as routing collapses onto a few experts.

    Returns (balance, hooks): balance[layer] is refreshed on every training-mode forward pass
    (eval passes leave it alone). Dense blocks are skipped. Call hook.remove() on each when done.
    """
    routers = [block.mlp.router for block in model.transformer.h if hasattr(block.mlp, "router")]
    balance = [None] * len(routers)

    def track(layer):
        def hook(router, _args, output):
            # TODO: Handle padding. data.py pads every batch (pad_to_multiple_of=64, pad = EOS), and this
            # hook counts padded positions as real tokens in both `shares` and `probs`, so padding skews
            # the loss. Ketu's packed data had no padding. Likely fix: pass the batch's attention_mask in
            # and average over real tokens only.
            if router.training:
                logits, _, choices = output                 # (B, T, E), _, (B, T, k)
                experts = logits.shape[-1]
                ids = torch.arange(experts, device=logits.device)
                shares = (choices.reshape(-1, 1) == ids).float().mean(0)    # (E,) no gradient
                probs = logits.float().softmax(-1).mean((0, 1))             # (E,) gradient flows here
                balance[layer] = experts * (shares * probs).sum()
        return hook

    hooks = [router.register_forward_hook(track(layer)) for layer, router in enumerate(routers)]
    return balance, hooks


@torch.no_grad()
def evaluate(model, loader, device):
    """Average loss over the loader. Forward pass only."""
    model.to(device)
    model.eval()

    batched_loss = []
    for batch in loader:
        # Passing labels to the model computes the (shifted) loss.
        with autocast(device):
            outputs = model(**to_device(batch, device), use_cache=False)  # no key-value cache (only for generation)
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


def check_same_model(run_dir, config):
    """Before resuming: stop if run_dir/config.json describes a different model than `config`.
    Runs before anything in the folder is overwritten, so the old run stays intact."""
    path = os.path.join(run_dir, "config.json")
    if config is None or not os.path.exists(path):
        return
    with open(path) as f:
        saved = json.load(f)
    new = asdict(config)
    differences = [f"  {key}: saved {saved.get(key)!r}, now {new.get(key)!r}"
                   for key in MODEL_FIELDS if saved.get(key) != new.get(key)]
    if differences:
        raise ValueError(
            f"{run_dir} holds a checkpoint of a different model:\n" + "\n".join(differences) + "\n"
            "Give this run another name, delete that folder, or start over (resume=False / run.py --no-resume)."
        )


def prepare_run(run_dir, model, optimizer, device, resume=False, config=None):
    """Set up the run folder and, if resuming, restore model + optimizer from checkpoints/last.pt.

    Returns (start_epoch, history): (0, []) for a fresh run or when there is no run_dir.
    """
    if run_dir is None:
        return 0, []

    last_path = os.path.join(run_dir, "checkpoints", "last.pt")
    resuming = resume and os.path.exists(last_path)
    if resuming:
        check_same_model(run_dir, config)  # before config.json below is overwritten

    os.makedirs(run_dir, exist_ok=True)
    if config is not None:
        config.save(os.path.join(run_dir, "config.json"))

    if resuming:
        checkpoint = load_checkpoint(last_path, model, optimizer, device)
        print(f"Resumed from {last_path} after epoch {checkpoint['epoch']}")
        return checkpoint["epoch"], checkpoint["history"]

    return 0, []


def train(model, train_loader, valid_loader, device, epochs=30, lr=0.001, run_dir=None, resume=False, config=None,
          log_every=10, load_balance_alpha=0.0):
    """Train for `epochs` epochs and return the per-epoch history (the model is trained in place).

    run_dir (optional): writes config.json, metrics.csv (after every epoch),
    checkpoints/last.pt (model + optimizer, for resuming) and checkpoints/best.pt
    (lowest validation loss so far).
    resume: continue from run_dir/checkpoints/last.pt if it exists.
    log_every: print a progress line every `log_every` batches (None/0 = only one line per epoch).
    Plain prints (no progress bar) so `tail -f` on a Slurm log shows where the run is.
    load_balance_alpha: weight of the load-balancing loss (averaged over MoE layers) added to
    the LM loss for the backward pass. 0 = off. Logged/saved losses stay the plain LM loss.
    """
    model.to(device)
    # Hooks go on before compiling, so the compiled model includes them.
    balance, hooks = track_balance(model) if load_balance_alpha else ([], [])
    setup_cuda(model, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    start_epoch, history = prepare_run(run_dir, model, optimizer, device, resume, config)
    best_valid = min((row["valid_loss"] for row in history), default=math.inf)

    n_batches = len(train_loader)
    for epoch in range(start_epoch, epochs):
        # evaluate() switches to eval mode, so switch back every epoch.
        model.train()
        batched_loss = []
        epoch_start = time.perf_counter()  # whole epoch, for metrics.csv
        for i, batch in enumerate(train_loader, 1):
            # Forward and backward pass. Passing labels to the model computes the loss.
            optimizer.zero_grad()
            with autocast(device):  # forward in bf16 on CUDA; backward runs outside autocast
                outputs = model(**to_device(batch, device), use_cache=False)  # no key-value cache (only for generation)
                loss = outputs.loss
            # TODO: Check whether averaging the balance loss over layers (.mean()) is standard. The papers
            # mostly seem to sum over layers, which only rescales alpha (mean = sum / num MoE layers), but it
            # matters when reusing alphas from the literature. Sources to check:
            #   - Switch Transformers, Fedus, Zoph & Shazeer (2021)
            #   - GShard, Lepikhin et al. (2020)
            #   - ST-MoE, Zoph et al. (2022)
            #   - Hugging Face transformers, load_balancing_loss_func in models/mixtral/modeling_mixtral.py
            #     (pools all layers' router logits into one calculation)
            objective = loss + load_balance_alpha * torch.stack(balance).mean() if balance else loss
            objective.backward()
            optimizer.step()

            batched_loss.append(loss.item())

            del outputs
            del loss
            del objective

            if i == 1:
                # Batch 1 includes compiling and warm-up, so the speed is measured from batch 2 on.
                start_time = time.perf_counter()
            if log_every and i % log_every == 0 and i > 1:
                recent = sum(batched_loss[-log_every:]) / log_every       # loss over the last log_every batches
                per_batch = (time.perf_counter() - start_time) / (i - 1)  # average since batch 1
                epoch_min = per_batch * n_batches / 60                    # estimated time for the whole epoch
                print(f"epoch {epoch + 1}/{epochs}  batch {i}/{n_batches}  loss {recent:.3f}  "
                      f"{per_batch * 1000:.0f} ms/batch  epoch eta {epoch_min:.1f} min", flush=True)

        elapsed = time.perf_counter() - epoch_start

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

    for hook in hooks:
        hook.remove()
    return history
