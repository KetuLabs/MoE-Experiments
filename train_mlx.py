"""Train the TinyStories MoE on Apple Silicon, with reusable packed token files."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import time
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from huggingface_hub import hf_hub_download
from mlx.utils import tree_flatten
from tokenizers import Tokenizer

from metal_optimizer import clip_and_adamw, supports_fused_adamw
from muon import MuonWithAdamW
from moe_mlx import TOKENIZER_ID, dense_teacher_mlps, from_torch, load_checkpoint, save_checkpoint

END_OF_STORY = "<|endoftext|>"


def read_stories(path, text_field="text"):
    """Read EOS-separated text, line-separated text, JSONL, or CSV."""
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".csv"}:
        with path.open(encoding="utf-8-sig", newline="") as source:
            if path.suffix.lower() == ".jsonl":
                records = (json.loads(line) for line in source if line.strip())
            else:
                records = csv.DictReader(source)
            for index, record in enumerate(records, start=1):
                if not isinstance(record, dict) or not isinstance(record.get(text_field), str):
                    raise ValueError(f"{path}, record {index}: expected a string field named {text_field!r}.")
                if text := record[text_field].strip():
                    yield text
        return
    if path.suffix.lower() != ".txt":
        raise ValueError(f"{path}: use .txt, .jsonl, or .csv.")

    tail = ""
    with path.open(encoding="utf-8-sig") as source:
        first = source.read(1024 * 1024)
        source.seek(0)
        if END_OF_STORY not in first:
            for line in source:
                if text := line.strip():
                    yield text
            return
        for chunk in iter(lambda: source.read(1024 * 1024), ""):
            *stories, tail = (tail + chunk).split(END_OF_STORY)
            for story in stories:
                if stripped := story.strip():
                    yield stripped
    if stripped := tail.strip():
        yield stripped


def pack_stories(source, stories, tokenizer, block_size, cache_dir, split):
    stat = source.stat()
    fingerprint = json.dumps([
        str(source.resolve()), stat.st_size, stat.st_mtime_ns, split,
        hashlib.sha256(tokenizer.to_str().encode()).hexdigest(),
    ])
    key = hashlib.sha256(fingerprint.encode()).hexdigest()[:24]
    path = cache_dir / f"{source.stem}-{key}.u16"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        eos = tokenizer.token_to_id(END_OF_STORY)
        if eos is None or tokenizer.get_vocab_size() > 65536:
            raise ValueError("The packed format requires an EOS token and 16-bit token IDs.")
        with NamedTemporaryFile(dir=cache_dir, delete=False) as output:
            staging = Path(output.name)
            try:
                for batch in itertools.batched(stories, 1024):
                    encoded = tokenizer.encode_batch(batch, add_special_tokens=False)
                    ids = itertools.chain.from_iterable((*item.ids, eos) for item in encoded)
                    np.fromiter(ids, dtype="<u2").tofile(output)
                output.close()
                staging.replace(path)
            finally:
                staging.unlink(missing_ok=True)
    size = path.stat().st_size // np.dtype("<u2").itemsize // block_size
    if not size:
        raise ValueError(f"{source} has no complete {block_size}-token blocks for {split}.")
    return np.memmap(path, dtype="<u2", mode="r", shape=(size, block_size))


def prepare_data(train_file, val_file, tokenizer, block_size, cache_dir, *, text_field="text"):
    if block_size < 2:
        raise ValueError("Block size must be at least 2 tokens.")
    val_file = Path(val_file) if val_file is not None else None
    val_suffix = "" if val_file is None or val_file.suffix.lower() == ".txt" else f":{text_field}"
    if train_file is None:
        if val_file is None:
            raise ValueError("Supply a training dataset or the TinyStories validation file for the toy split.")
        stories = list(read_stories(val_file, text_field))
        cut = int(len(stories) * 0.95)
        train = pack_stories(val_file, stories[:cut], tokenizer, block_size, cache_dir,
                             "first-95-percent" + val_suffix)
        val = pack_stories(val_file, stories[cut:], tokenizer, block_size, cache_dir,
                           "last-5-percent" + val_suffix)
        print(f"Toy split of {val_file}")
    else:
        train_file = Path(train_file)
        if val_file is not None and train_file.samefile(val_file):
            raise ValueError("Use a separate validation file or omit --train-file for the toy split.")
        cache_suffix = "" if train_file.suffix.lower() == ".txt" else f":{text_field}"
        if val_file is None:
            def partition(held_out):
                return (text for index, text in enumerate(read_stories(train_file, text_field))
                        if (index % 20 == 19) == held_out)

            train = pack_stories(train_file, partition(False), tokenizer, block_size, cache_dir,
                                 "exclude-every-20th" + cache_suffix)
            val = pack_stories(train_file, partition(True), tokenizer, block_size, cache_dir,
                               "every-20th" + cache_suffix)
            print(f"Training on {train_file} with every 20th nonempty record held out")
        else:
            train = pack_stories(train_file, read_stories(train_file, text_field), tokenizer,
                                 block_size, cache_dir, "all" + cache_suffix)
            val = pack_stories(val_file, read_stories(val_file, text_field), tokenizer,
                               block_size, cache_dir, "all" + val_suffix)
            print(f"Training on {train_file}, validating on {val_file}")
    print(f"Train blocks: {len(train):,} | validation blocks: {len(val):,}")
    return train, val


def batches(blocks, batch_size, seed, *, include_partial_batch=False):
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(blocks))
        stop = len(order) if include_partial_batch else len(order) - batch_size + 1
        for start in range(0, stop, batch_size):
            yield mx.array(blocks[order[start:start + batch_size]].astype(np.int32))


def evaluate(model, blocks, batch_size, max_batches=50):
    total, tokens, totals = 0.0, 0, None
    for start in range(0, min(len(blocks), max_batches * batch_size), batch_size):
        ids = mx.array(blocks[start:start + batch_size].astype(np.int32))
        ce, _, counts = model.loss_terms(ids, with_grad=False)
        mx.eval(ce, counts)
        n = ids.shape[0] * (ids.shape[1] - 1)
        total += ce.item() * n
        tokens += n
        counts = [np.array(x, dtype=np.int64) for x in counts]
        totals = counts if totals is None else [old + new for old, new in zip(totals, counts, strict=True)]
    return total / tokens, [counts / counts.sum() for counts in totals]


def observed_vocabulary(blocks, vocab_size, chunk=1 << 24):
    """Return the sorted token IDs that occur in ``blocks`` and a full-vocabulary remap."""
    flat = np.asarray(blocks).reshape(-1)
    seen = np.zeros(vocab_size, dtype=bool)
    for start in range(0, flat.size, chunk):
        seen[np.unique(flat[start:start + chunk])] = True
    token_ids = np.flatnonzero(seen)
    remap = np.zeros(vocab_size, dtype=np.int32)
    remap[token_ids] = np.arange(token_ids.size, dtype=np.int32)
    return mx.array(token_ids.astype(np.int32)), mx.array(remap)


def _learning_rate(step, steps, peak, warmup, decay_start):
    """Linear warmup, a plateau, then cosine decay over the last ``1 - decay_start``."""
    decay_fraction = max(0.0, (step / steps - decay_start) / (1 - decay_start))
    return peak * min((step + 1) / warmup, 0.5 * (1 + math.cos(math.pi * decay_fraction)))


def _default_warmup(steps, warmup_steps):
    return max(1, min(200, steps // 10)) if warmup_steps is None else max(1, warmup_steps)


def _make_optimizer(name, model, lr, weight_decay):
    if name == "adamw":
        optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay, bias_correction=True)
        optimizer.init(model.trainable_parameters())
        return optimizer
    if name == "muon":
        return MuonWithAdamW(model.trainable_parameters(), lr, weight_decay)
    raise ValueError(f"Unknown optimizer {name!r}; use 'adamw' or 'muon'.")


def _make_update(model, objective, optimizer, clip_norm, fused_optimizer, compile_step):
    """Return a clipped AdamW step on ``objective`` and the state it changes.

    ``objective`` returns the loss to minimize followed by values to report;
    the step returns those values.
    """
    value_and_grad = nn.value_and_grad(model, objective)
    fused = (fused_optimizer and isinstance(optimizer, optim.AdamW)
             and supports_fused_adamw(optimizer, model.trainable_parameters()))

    def update(*args):
        (_, *reported), grads = value_and_grad(*args)
        if fused:
            # Same math as clip_grad_norm plus AdamW, in a few Metal kernels.
            model.update(clip_and_adamw(optimizer, grads, model.trainable_parameters(), clip_norm))
        else:
            grads, _ = optim.clip_grad_norm(grads, clip_norm)
            model.update(optimizer.apply_gradients(grads, model.trainable_parameters()))
        return tuple(reported)

    state = [model.state, optimizer.state]
    if compile_step:
        update = mx.compile(update, inputs=state, outputs=state)
    return update, state


def calibrate(model, train_blocks, dense_mlps, *, steps, batch_size=16, lr=1e-2, warmup_steps=None,
              decay_start=0.0, aux_weight=1.0, weight_decay=0.01, clip_norm=1.0, seed=0,
              queue_depth=8, log_every=400, optimizer="muon", compile_step=True,
              fused_optimizer=True):
    """Fit fresh routers and experts to the dense teacher's MLPs, layer by layer.

    The frozen backbone runs with the dense MLPs, so every layer's input is
    the one the pretrained model produces. Each layer's experts regress onto
    the dense MLP output for that input, using squared error divided by the
    output energy, plus the load-balancing term. No vocabulary projection
    runs and no gradient crosses layers, so an update costs a fraction of a
    language-model step. Batches stream from ``train_blocks``. The learning
    rate warms up, then cosine-decays from ``decay_start``. The regression
    signal is strong, so the load-balancing weight is much larger than in
    language-model training; at 0.01, half the experts in most layers went
    unused. Returns
    ``(update, objective)`` pairs logged during the run.
    """
    if steps < 1 or len(train_blocks) < batch_size:
        raise ValueError("Calibration requires positive steps and at least one complete batch.")
    if queue_depth < 1 or not 0 <= decay_start < 1:
        raise ValueError("Queue depth must be positive and decay start must be in [0, 1).")
    if len(dense_mlps) != len(model.h):
        raise ValueError("Supply one dense teacher MLP per layer.")
    optimizer = _make_optimizer(optimizer, model, lr, weight_decay)

    def objective(ids):
        errors, balances = model.layer_errors(ids, dense_mlps)
        error, balance = errors.mean(), balances.mean()
        return error + aux_weight * balance, error, balance

    update, state = _make_update(model, objective, optimizer, clip_norm, fused_optimizer, compile_step)
    warmup = _default_warmup(steps, warmup_steps)
    stream = batches(train_blocks, batch_size, seed)
    history = []
    start = time.perf_counter()
    for step in range(steps):
        optimizer.learning_rate = _learning_rate(step, steps, lr, warmup, decay_start)
        error, balance = update(next(stream))
        completed = step + 1
        log = completed % log_every == 0 or completed == steps
        if not log and completed % queue_depth:
            mx.async_eval(*state, error, balance)
            continue
        mx.eval(*state, error, balance)
        if log:
            history.append((completed, error.item()))
            print(f"Calibration {completed:,} | relative MLP error {error.item():.4f} | "
                  f"aux {balance.item():.4f}", flush=True)
    print(f"Calibrated {steps:,} updates in {time.perf_counter() - start:.1f} s", flush=True)
    return history


def train(model, train_blocks, val_blocks, *, steps, batch_size=16, lr=3e-4,
          aux_weight=0.01, eval_every=None, eval_batches=50, seed=0, compile_step=True,
          queue_depth=1, decay_start=0.0, sample_fraction=1.0, sample_until=0.0,
          warmup_steps=None, weight_decay=0.01, clip_norm=1.0, optimizer="muon", fused_optimizer=True,
          observed_vocab=False, include_partial_batch=False):
    steps_per_epoch, remainder = divmod(len(train_blocks), batch_size)
    steps_per_epoch += int(include_partial_batch and remainder > 0)
    if steps < 1 or steps_per_epoch < 1:
        raise ValueError("Training requires positive steps and at least one complete batch.")
    if queue_depth < 1 or not 0 <= decay_start < 1:
        raise ValueError("Queue depth must be positive and decay start must be in [0, 1).")
    if not 0 < sample_fraction <= 1 or not 0 <= sample_until <= 1:
        raise ValueError("Loss sampling requires a fraction in (0, 1] and a duration in [0, 1].")
    if warmup_steps is not None and warmup_steps < 0:
        raise ValueError("Warmup steps must be nonnegative.")
    eval_every = eval_every or max(1, steps_per_epoch // 10)
    optimizer = _make_optimizer(optimizer, model, lr, weight_decay)

    vocab = None
    if observed_vocab:
        # Training labels never leave this set, so the softmax skips the rest.
        # Validation still scores the full vocabulary.
        vocab = observed_vocabulary(train_blocks, model.config["vocab_size"])
        print(f"Training softmax over the {vocab[0].size:,} observed tokens of "
              f"{model.config['vocab_size']:,}")

    def objective(ids, indices):
        ce, balance, _ = model.loss_terms(ids, indices if indices.size else None, vocab=vocab)
        return ce + aux_weight * balance, ce, balance

    update, state = _make_update(model, objective, optimizer, clip_norm, fused_optimizer, compile_step)

    def validate(step):
        loss, shares = evaluate(model, val_blocks, batch_size, eval_batches)
        history.append((step, loss))
        print(f"Step {step:,} | val CE {loss:.4f} | expert share "
              f"{min(x.min() for x in shares):.3f}–{max(x.max() for x in shares):.3f}", flush=True)

    history = []
    param_count = sum(value.size for _, value in tree_flatten(model.trainable_parameters()))
    print(f"Trainable parameters: {param_count:,} | steps per epoch: {steps_per_epoch:,}")
    validate(0)
    warmup = _default_warmup(steps, warmup_steps)
    tokens_per_step = batch_size * train_blocks.shape[1]
    target_count = tokens_per_step - batch_size
    sample_steps = int(steps * sample_until) if sample_fraction < 1 else 0
    full = mx.array([], dtype=mx.int32)
    masks = []
    if sample_steps:
        kept = max(1, int(target_count * sample_fraction))
        positions = np.arange(kept, dtype=np.int64) * target_count // kept
        phases = Fraction(sample_fraction).limit_denominator(100).denominator
        masks = [mx.array(np.sort((positions + phase + 1) % target_count).astype(np.int32))
                 for phase in range(phases)]
        mx.eval(masks)
        print(f"Loss sampling: {kept:,}/{target_count:,} positions through step {sample_steps:,}.")
    stream = batches(train_blocks, batch_size, seed, include_partial_batch=include_partial_batch)
    timing_warmup = min(max(5, queue_depth), steps - 1)
    pending = 0
    timed_tokens = 0
    elapsed = 0.0
    start = time.perf_counter()
    for step in range(steps):
        ids = next(stream)
        optimizer.learning_rate = _learning_rate(step, steps, lr, warmup, decay_start)
        indices = masks[step % len(masks)] if step < sample_steps and ids.shape[0] == batch_size else full
        ce, balance = update(ids, indices)
        pending += 1
        completed = step + 1
        if completed > timing_warmup:
            timed_tokens += ids.size
        log = completed % 50 == 0
        check = completed % eval_every == 0 or completed == steps
        if pending < queue_depth and not (log or check or completed == timing_warmup):
            mx.async_eval(*state, ce, balance)
            continue
        mx.eval(*state, ce, balance)
        if completed > timing_warmup:
            elapsed += time.perf_counter() - start
        if log:
            print(f"Step {completed:,} | train CE {ce.item():.4f} | aux {balance.item():.4f}", flush=True)
        if check:
            validate(completed)
        pending = 0
        start = time.perf_counter()

    measured = steps - timing_warmup
    sec_per_step = elapsed / measured
    print(f"{1000 * sec_per_step:.2f} ms/step | {timed_tokens / elapsed:,.0f} tokens/s "
          f"({measured:,} timed steps, validation excluded)", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-pytorch", type=Path, help="Import weights from the notebook's .pt checkpoint.")
    source.add_argument("--from-mlx", type=Path, help="Warm-start from native weights with a new optimizer.")
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--steps", type=int, help="Number of updates, default 2,000.")
    run.add_argument("--epochs", type=int, help="Number of complete passes over packed training blocks.")
    parser.add_argument("--train-file", type=Path, help="Defaults to data/TinyStories-train.txt if present.")
    parser.add_argument("--val-file", type=Path, default=Path("data/TinyStories-valid.txt"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".mlx-cache"))
    parser.add_argument("--output", type=Path, default=Path("moe_stage1_mlx.safetensors"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibration-steps", type=int, default=3200,
                        help="Dense-teacher calibration updates for fresh experts (0 skips; checkpoints skip).")
    parser.add_argument("--calibration-lr", type=float, default=1e-2)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon",
                        help="Muon for expert matrices with AdamW for the rest, or AdamW throughout.")
    parser.add_argument("--observed-vocab", action="store_true",
                        help="Train the softmax over tokens that occur in the training data only.")
    parser.add_argument("--top-k", type=int, default=2, help="Top-k for a fresh model or .pt import.")
    parser.add_argument("--fp32-head", action="store_true")
    parser.add_argument("--metal-attention", action=argparse.BooleanOptionalAction, default=True,
                        help="Use the four-channel Metal attention kernels on supported shapes.")
    parser.add_argument("--metal-routing", action=argparse.BooleanOptionalAction, default=True,
                        help="Use the four-expert top-2 Metal dispatch kernels on supported batches.")
    parser.add_argument("--metal-loss", action=argparse.BooleanOptionalAction, default=True,
                        help="Use the tiled Metal vocabulary loss on supported hardware and batches.")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                        help="Compile the training step with MLX (enabled by default).")
    parser.add_argument("--generate", metavar="PROMPT", help="Generate a short sample after training.")
    args = parser.parse_args()
    if args.calibration_steps < 0 or not math.isfinite(args.calibration_lr) or args.calibration_lr <= 0:
        parser.error("--calibration-steps must be nonnegative and --calibration-lr finite and positive")
    for name in ("batch_size", "eval_batches", "steps", "epochs", "eval_every"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.block_size < 2 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--block-size must be at least 2 and --lr must be finite and positive")
    if args.output.suffix != ".safetensors":
        parser.error("--output must end in .safetensors")
    if not mx.metal.is_available():
        parser.error("This training path requires access to an Apple Silicon GPU.")

    mx.set_default_device(mx.gpu)
    mx.random.seed(args.seed)
    model_options = dict(bf16_head=not args.fp32_head, metal_attention=args.metal_attention,
                         metal_routing=args.metal_routing, metal_loss=args.metal_loss)
    if args.from_mlx:
        model = load_checkpoint(args.from_mlx, **model_options)
    else:
        model = from_torch(args.from_pytorch, top_k=args.top_k, **model_options)
    if args.block_size > model.config["max_position_embeddings"]:
        parser.error("--block-size exceeds the model's position embeddings")

    tokenizer = Tokenizer.from_file(hf_hub_download(TOKENIZER_ID, "tokenizer.json"))
    default_train = Path("data/TinyStories-train.txt")
    train_file = args.train_file or (default_train if default_train.is_file() else None)
    train_blocks, val_blocks = prepare_data(train_file, args.val_file, tokenizer, args.block_size, args.cache_dir)
    steps = args.epochs * (len(train_blocks) // args.batch_size) if args.epochs else args.steps or 2000
    if args.calibration_steps and not (args.from_mlx or args.from_pytorch):
        calibrate(model, train_blocks, dense_teacher_mlps(), steps=args.calibration_steps,
                  batch_size=args.batch_size, lr=args.calibration_lr, seed=args.seed + 1,
                  optimizer=args.optimizer, compile_step=args.compile)
    train(model, train_blocks, val_blocks, steps=steps, batch_size=args.batch_size, lr=args.lr,
          eval_every=args.eval_every, eval_batches=args.eval_batches, seed=args.seed, compile_step=args.compile,
          optimizer=args.optimizer, observed_vocab=args.observed_vocab)
    save_checkpoint(model, args.output)
    print(f"Saved {args.output}")
    if args.generate:
        prompt = tokenizer.encode(args.generate, add_special_tokens=False).ids
        if not prompt:
            parser.error("--generate requires a nonempty prompt")
        print(tokenizer.decode(model.generate(mx.array([prompt]), new_tokens=20)[0].tolist()))


if __name__ == "__main__":
    main()
