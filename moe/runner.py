"""Training and evaluation loops, metrics CSV, checkpoints and run provenance.

Everything a run does comes from its RunConfig, so config.json fully describes it.
Reported losses are always the plain next-token loss, averaged over real (scored) tokens.
"""

import csv
import functools
import json
import math
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from moe.config import RUNTIME_FIELDS
from moe.losses import RouterRecorder, expert_counts, load_summary, router_losses
from moe.model import Mixture, set_trainable

REPO_DIR = Path(__file__).resolve().parent.parent
EVAL_CHUNK = 8_192  # rows of logits at a time when scoring, so the 50,257-wide head fits in memory


def set_seed(seed):
    """Seed Python, NumPy and PyTorch (CPU and every GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch, device):
    """Move the collator's batch (input_ids, attention_mask, labels) onto the device.
    non_blocking: the DataLoader pins memory on CUDA, so the copy overlaps with compute."""
    return {key: batch[key].to(device, non_blocking=True) for key in ("input_ids", "attention_mask", "labels")}


def is_cuda(device):
    return str(device).startswith("cuda")


def autocast(device):
    """bf16 mixed precision on CUDA: matrix multiplies run in bfloat16, while the loss, LayerNorms
    and the router stay in float32. bf16 needs no gradient scaler. Does nothing on CPU/MPS."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda(device))


def setup_cuda(model, device):
    """CUDA only: compile the transformer body and allow TF32 for the remaining float32 matmuls.

    torch.compile merges the many small GPU operations into a few Triton kernels (needs the
    `triton` package); the first steps are slow while it compiles. Only model.transformer is
    compiled because the head and loss run in lm_loss(). .compile() works in place, so state_dict
    keys (and therefore checkpoints) stay the same as without it.
    """
    if not is_cuda(device):
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Training, evaluation (no_grad, fp32) and each padded length (moe/dataset.py) are separate
    # compiled versions; the default limit of 8 is too low for all of them.
    torch._dynamo.config.recompile_limit = 32
    model.transformer.compile()


def use_fused_loss(model, device, requested):
    if requested and (not is_cuda(device) or model.config.hidden_size != 64):
        print("fused_loss needs CUDA and a 64-wide model: using the standard loss", flush=True)
        return False
    return requested


def use_triton_experts(model, device, requested):
    """Switch every Mixture to the Triton router/expert kernels. They run outside torch.compile
    (each MoE layer is one opaque step), the rest of the model stays compiled."""
    mixtures = [module for module in model.modules() if isinstance(module, Mixture)]
    if not requested or not mixtures:
        return False
    if not is_cuda(device):
        print("triton_experts needs CUDA: using the PyTorch experts", flush=True)
        return False
    for module in mixtures:
        module.use_triton = True
        module.forward = torch.compiler.disable(module.forward)
    return True


@functools.cache
def _fused_cross_entropy():
    from moe.kernels.loss import linear_cross_entropy

    return torch.compiler.disable(linear_cross_entropy)


def lm_loss(model, batch, fused=False):
    """Mean next-token loss over scored targets (labels != -100), the same as model(**batch).loss.

    fused: Triton loss that rounds the logits to bf16 like the autocast head does, without ever
    materializing them (they are batch x length x 50,257).
    """
    hidden = model.transformer(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                               use_cache=False).last_hidden_state[:, :-1]
    labels = batch["labels"][:, 1:].reshape(-1)
    hidden = hidden.reshape(-1, hidden.shape[-1])
    if fused:
        return _fused_cross_entropy()(hidden, model.lm_head.weight, labels)
    return F.cross_entropy(model.lm_head(hidden).float(), labels, ignore_index=-100)


def lm_loss_sum(model, batch):
    """(sum of next-token losses, number of scored targets) in float32, a few thousand rows of logits at a time."""
    hidden = model.transformer(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                               use_cache=False).last_hidden_state[:, :-1]
    labels = batch["labels"][:, 1:].reshape(-1)
    hidden = hidden.reshape(-1, hidden.shape[-1]).float()
    weight = model.lm_head.weight.float()
    total = hidden.new_zeros(())
    for start in range(0, len(labels), EVAL_CHUNK):
        logits = hidden[start:start + EVAL_CHUNK] @ weight.T
        total += F.cross_entropy(logits, labels[start:start + EVAL_CHUNK], ignore_index=-100, reduction="sum")
    return total, (labels != -100).sum()


@torch.no_grad()
def score(model, loader, device, recorder=None):
    """Next-token loss over every scored token of the loader, in float32, plus expert usage.

    Each token counts once, whatever the batch size or padding (the average of per-batch
    averages would weight short batches more). Returns {"loss", "tokens", "shares",
    "load_entropy", "min_expert_share"}; the last three describe routing (see load_summary).

    Always uses the PyTorch router and experts, also when training used triton_experts (bf16
    kernels), so a run's own scores match `python -m moe.score` on its checkpoint exactly.
    """
    model.to(device)
    model.eval()
    # Iterating a DataLoader draws a worker seed from PyTorch's RNG; save/restore it so
    # evaluating at step 0 or mid-epoch never shifts training dropout.
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    own_recorder = recorder is None
    if own_recorder:
        recorder = RouterRecorder(model)
    mixtures = [module for module in model.modules() if isinstance(module, Mixture)]
    triton = [module.use_triton for module in mixtures]
    for module in mixtures:
        module.use_triton = False
    total, tokens, counts = 0.0, 0, None  # summed on the CPU in float64 (MPS has no float64)
    try:
        for batch in loader:
            batch = to_device(batch, device)
            loss_sum, scored = lm_loss_sum(model, batch)
            total += loss_sum.item()
            tokens += scored.item()
            if len(recorder):
                batch_counts = expert_counts(recorder, batch["attention_mask"])
                counts = batch_counts if counts is None else [a + b for a, b in zip(counts, batch_counts)]
                recorder.clear()
    finally:
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
        for module, enabled in zip(mixtures, triton):
            module.use_triton = enabled
        if own_recorder:
            recorder.remove()
    counts = [c.cpu() for c in counts] if counts else []
    return {"loss": total / max(tokens, 1), "tokens": tokens, **load_summary(counts)}


def evaluate(model, loader, device):
    """Token-weighted mean next-token loss over the loader (see score)."""
    return score(model, loader, device)["loss"]


def lr_factor(step, total_steps, warmup_fraction, schedule):
    """Learning-rate multiplier at optimizer step `step` (0-based): linear warmup, then cosine to 0 or constant."""
    warmup = int(warmup_fraction * total_steps)
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress))


def lr_multiplier(step, cfg, steps_per_epoch):
    """Learning rate at optimizer step `step` as a multiple of cfg.lr.

    One stage: lr_factor over the whole run. Two stages (freeze_backbone_epochs > 0): the frozen
    stage runs its own warmup and schedule at cfg.lr; the unfrozen stage starts again with a warmup
    and schedule at cfg.unfrozen_lr (or cfg.lr).
    """
    total = cfg.epochs * steps_per_epoch
    frozen = cfg.freeze_backbone_epochs * steps_per_epoch
    if step < frozen:
        return lr_factor(step, frozen, cfg.warmup_fraction, cfg.lr_schedule)
    scale = (cfg.unfrozen_lr if cfg.unfrozen_lr is not None else cfg.lr) / cfg.lr
    return scale * lr_factor(step - frozen, total - frozen, cfg.warmup_fraction, cfg.lr_schedule)


def save_checkpoint(path, model, optimizer=None, epoch=None, history=None, scheduler=None, progress=None,
                    step_history=None):
    """Weights via state_dict (from_pretrained would drop the MoE layers), plus optimizer,
    scheduler and progress when resuming should be possible."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "history": history,
            "step_history": step_history,
            "progress": progress,
            # Dropout draws from these; restoring them makes a resumed run match an uninterrupted one.
            "rng": {"torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        },
        path,
    )


def load_checkpoint(path, model, optimizer=None, device="cpu", scheduler=None):
    """Load weights into `model` (built with the same architecture first, e.g. models.build_model(cfg))."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint


def write_metrics(history, path):
    if not history:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def record_step(step_history, run_dir, epoch, step, tokens_seen, train_loss, valid, lr):
    """Append one step-level evaluation row and flush steps.csv if a run_dir is active.

    expert_shares is a JSON list per MoE layer of each expert's share of the validation tokens
    ("[]" for a dense model); read it back with json.loads.
    """
    step_history.append({
        "epoch": epoch, "step": step, "tokens_seen": tokens_seen,
        "train_loss": train_loss, "valid_loss": valid["loss"],
        "load_entropy": valid["load_entropy"], "min_expert_share": valid["min_expert_share"], "lr": lr,
        "expert_shares": json.dumps(valid["shares"]),
    })
    if run_dir is not None:
        write_metrics(step_history, os.path.join(run_dir, "steps.csv"))


def check_same_run(run_dir, config):
    """Before resuming: stop if run_dir/config.json differs from `config` in anything but RUNTIME_FIELDS.

    A changed learning rate, loss weight or epoch count (which sets the schedule) would silently
    turn the run into a mix of two experiments. Runs before anything in the folder is overwritten.
    """
    path = os.path.join(run_dir, "config.json")
    if config is None or not os.path.exists(path):
        return
    with open(path) as f:
        saved = json.load(f)
    new = asdict(config)
    differences = [f"  {key}: saved {saved.get(key)!r}, now {new.get(key)!r}"
                   for key in sorted(set(saved) | set(new))
                   if key not in RUNTIME_FIELDS and saved.get(key) != new.get(key)]
    if differences:
        raise ValueError(
            f"{run_dir} holds a run with different settings:\n" + "\n".join(differences) + "\n"
            "Give this run another name, delete that folder, or start over (resume=False / run.py --no-resume)."
        )


def git_state():
    """(commit, dirty) of the code that is running, or (None, None) outside a git checkout."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def provenance(device, **extra):
    """Where and with what code a run (or part of one) ran."""
    import transformers

    commit, dirty = git_state()
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": commit,
        "git_dirty": dirty,
        "host": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "device": torch.cuda.get_device_name(device) if is_cuda(device) else str(device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        **extra,
    }


def record_provenance(run_dir, entry):
    """Append one session (a start or a resume) to run_dir/provenance.json."""
    path = os.path.join(run_dir, "provenance.json")
    sessions = []
    if os.path.exists(path):
        with open(path) as f:
            sessions = json.load(f)
    sessions.append(entry)
    with open(path, "w") as f:
        json.dump(sessions, f, indent=2)


def prepare_run(run_dir, model, optimizer, scheduler, device, resume=False, config=None):
    """Set up the run folder and, if resuming, restore model, optimizer and schedule from checkpoints/last.pt.

    Returns (start_epoch, history, progress, step_history): (0, [], zeros, []) for a fresh run.
    """
    fresh = 0, [], {"steps": 0, "tokens_seen": 0, "eval_loss_sum": 0.0, "eval_tokens": 0}, []
    if run_dir is None:
        return fresh

    last_path = os.path.join(run_dir, "checkpoints", "last.pt")
    resuming = resume and os.path.exists(last_path)
    if resuming:
        check_same_run(run_dir, config)  # before config.json below is overwritten

    os.makedirs(run_dir, exist_ok=True)
    if config is not None:
        config.save(os.path.join(run_dir, "config.json"))

    if resuming:
        checkpoint = load_checkpoint(last_path, model, optimizer, device, scheduler)
        rng = checkpoint.get("rng") or {}
        if "torch" in rng:
            torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
        step_history = list(checkpoint.get("step_history") or [])
        if step_history:
            write_metrics(step_history, os.path.join(run_dir, "steps.csv"))
        print(f"Resumed from {last_path} after epoch {checkpoint['epoch']}")
        return checkpoint["epoch"], checkpoint["history"], checkpoint.get("progress") or fresh[2], step_history

    return fresh


def train(model, train_loader, valid_loader, device, config, run_dir=None, resume=False, stop_after_epochs=None):
    """Train as `config` (a RunConfig) says and return the per-epoch history (the model is trained in place).

    run_dir (optional): writes config.json, provenance.json, metrics.csv (after every epoch),
    checkpoints/last.pt (for resuming) and checkpoints/best.pt (lowest validation loss so far).
    resume: continue from run_dir/checkpoints/last.pt if it exists; the result is the same as an
    uninterrupted run (same batches, same schedule).
    stop_after_epochs: stop after this many epochs in this call (the run can be resumed later).
    Plain prints (no progress bar) so `tail -f` on a Slurm log shows where the run is.
    """
    cfg = config
    model.to(device)
    recorder = RouterRecorder(model)  # hooks go on before compiling, so the compiled model includes them
    triton_experts = use_triton_experts(model, device, cfg.triton_experts)
    fused = use_fused_loss(model, device, cfg.fused_loss)
    setup_cuda(model, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                  fused=True if is_cuda(device) else None)
    n_batches = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_multiplier(step, cfg, n_batches))

    start_epoch, history, progress, step_history = prepare_run(
        run_dir, model, optimizer, scheduler, device, resume, cfg
    )
    if run_dir is not None:
        record_provenance(run_dir, provenance(device, start_epoch=start_epoch, fused_loss=fused,
                                              triton_experts=triton_experts))
    best_valid = min((row["valid_loss"] for row in history), default=math.inf)
    router_alphas = cfg.load_balance_alpha or cfg.router_z_alpha
    eval_loss_sum = torch.tensor(progress.get("eval_loss_sum", 0.0), device=device, dtype=torch.float32)
    eval_tokens = torch.tensor(progress.get("eval_tokens", 0), device=device, dtype=torch.long)

    if cfg.eval_every and start_epoch == 0:
        valid0 = score(model, valid_loader, device, recorder)
        record_step(step_history, run_dir, epoch=0, step=0, tokens_seen=0, train_loss=None, valid=valid0,
                    lr=scheduler.get_last_lr()[0])
        print(f"step 0  valid {valid0['loss']:.4f}", flush=True)

    for epoch in range(start_epoch, cfg.epochs):
        if stop_after_epochs is not None and epoch - start_epoch >= stop_after_epochs:
            break
        if len(recorder):
            set_trainable(model, experts_only=not cfg.train_full_model or epoch < cfg.freeze_backbone_epochs)
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        # score() switches to eval mode, so switch back every epoch.
        model.train()
        # Running sums stay on the GPU (no .item() per step): [loss, balance, z] x scored tokens, and tokens.
        sums = torch.zeros(3, device=device)
        tokens = torch.zeros((), device=device, dtype=torch.long)
        window_sums, window_tokens = sums.clone(), tokens.clone()
        epoch_start = time.perf_counter()  # whole epoch, for metrics.csv
        for i, batch in enumerate(train_loader, 1):
            batch = to_device(batch, device)
            scored = (batch["labels"][:, 1:] != -100).sum()
            with autocast(device):  # forward in bf16 on CUDA; backward runs outside autocast
                loss = lm_loss(model, batch, fused)
            if len(recorder):
                with torch.set_grad_enabled(bool(router_alphas)):
                    balance, z = router_losses(recorder, batch["attention_mask"])
                recorder.clear()
                objective = loss + cfg.load_balance_alpha * balance + cfg.router_z_alpha * z if router_alphas else loss
            else:
                balance = z = torch.zeros((), device=device)
                objective = loss
            objective.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            step_sums = torch.stack([loss.detach(), balance.detach(), z.detach()]).float() * scored
            sums += step_sums
            tokens += scored
            window_sums += step_sums
            window_tokens += scored
            eval_loss_sum += step_sums[0]
            eval_tokens += scored
            del loss, objective, balance, z

            if i == 1:
                # Batch 1 includes compiling and warm-up, so the speed is measured from batch 2 on.
                start_time = time.perf_counter()
                window_sums.zero_()
                window_tokens.zero_()
            if cfg.log_every and i % cfg.log_every == 0 and i > 1:
                recent = (window_sums[0] / window_tokens.clamp_min(1)).item()  # one sync per log line
                per_batch = (time.perf_counter() - start_time) / (i - 1)  # average since batch 1
                epoch_min = per_batch * n_batches / 60                    # estimated time for the whole epoch
                print(f"epoch {epoch + 1}/{cfg.epochs}  batch {i}/{n_batches}  loss {recent:.3f}  "
                      f"lr {scheduler.get_last_lr()[0]:.2e}  {per_batch * 1000:.0f} ms/batch  "
                      f"epoch eta {epoch_min:.1f} min", flush=True)
                window_sums.zero_()
                window_tokens.zero_()
            global_step = progress["steps"] + i
            if cfg.eval_every and global_step % cfg.eval_every == 0 and i < n_batches:
                step_train_loss = (eval_loss_sum / eval_tokens.clamp_min(1)).item()
                eval_loss_sum.zero_()
                eval_tokens.zero_()
                step_valid = score(model, valid_loader, device, recorder)
                model.train()
                record_step(step_history, run_dir, epoch=epoch + 1, step=global_step,
                            tokens_seen=progress["tokens_seen"] + tokens.item(), train_loss=step_train_loss,
                            valid=step_valid, lr=scheduler.get_last_lr()[0])
                print(f"epoch {epoch + 1}/{cfg.epochs}  step {global_step}  train {step_train_loss:.4f}  "
                      f"valid {step_valid['loss']:.4f}", flush=True)

        elapsed = time.perf_counter() - epoch_start
        epoch_tokens = tokens.item()
        train_loss, balance_loss, z_loss = (sums / max(epoch_tokens, 1)).tolist()
        valid = score(model, valid_loader, device, recorder)
        total_steps = progress["steps"] + n_batches
        total_tokens = progress["tokens_seen"] + epoch_tokens
        if cfg.eval_every and total_steps % cfg.eval_every == 0:
            step_train_loss = (eval_loss_sum / eval_tokens.clamp_min(1)).item()
            eval_loss_sum.zero_()
            eval_tokens.zero_()
            record_step(step_history, run_dir, epoch=epoch + 1, step=total_steps, tokens_seen=total_tokens,
                        train_loss=step_train_loss, valid=valid, lr=scheduler.get_last_lr()[0])
        progress = {
            "steps": total_steps, "tokens_seen": total_tokens,
            "eval_loss_sum": eval_loss_sum.item(), "eval_tokens": eval_tokens.item(),
        }
        history.append({
            "epoch": epoch + 1, "train_loss": train_loss, "valid_loss": valid["loss"],
            "balance_loss": balance_loss if len(recorder) else None, "z_loss": z_loss if len(recorder) else None,
            "load_entropy": valid["load_entropy"], "min_expert_share": valid["min_expert_share"],
            "lr": scheduler.get_last_lr()[0], "steps": progress["steps"], "tokens_seen": progress["tokens_seen"],
            "time_s": elapsed, "tokens_per_s": epoch_tokens / elapsed,
        })

        print(f"epoch {epoch + 1}/{cfg.epochs} done  train {train_loss:.4f}  valid {valid['loss']:.4f}  "
              f"time {elapsed / 60:.1f} min", flush=True)

        if run_dir is not None:
            write_metrics(history, os.path.join(run_dir, "metrics.csv"))
            save_checkpoint(os.path.join(run_dir, "checkpoints", "last.pt"), model, optimizer, epoch + 1, history,
                            scheduler, progress, step_history)
            if valid["loss"] < best_valid:
                best_valid = valid["loss"]
                save_checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"), model, epoch=epoch + 1)

    recorder.remove()
    return history
