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
from moe_mlx import TOKENIZER_ID, from_torch, load_checkpoint, save_checkpoint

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


def batches(blocks, batch_size, seed):
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(blocks))
        for start in range(0, len(order) - batch_size + 1, batch_size):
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


def train(model, train_blocks, val_blocks, *, steps, batch_size=16, lr=3e-4,
          aux_weight=0.01, eval_every=None, eval_batches=50, seed=0, compile_step=True,
          queue_depth=1, decay_start=0.0, sample_fraction=1.0, sample_until=0.0,
          warmup_steps=None, weight_decay=0.01, clip_norm=1.0, fused_optimizer=True):
    steps_per_epoch = len(train_blocks) // batch_size
    if steps < 1 or steps_per_epoch < 1:
        raise ValueError("Training requires positive steps and at least one complete batch.")
    if queue_depth < 1 or not 0 <= decay_start < 1:
        raise ValueError("Queue depth must be positive and decay start must be in [0, 1).")
    if not 0 < sample_fraction <= 1 or not 0 <= sample_until <= 1:
        raise ValueError("Loss sampling requires a fraction in (0, 1] and a duration in [0, 1].")
    if warmup_steps is not None and warmup_steps < 0:
        raise ValueError("Warmup steps must be nonnegative.")
    eval_every = eval_every or max(1, steps_per_epoch // 10)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay, bias_correction=True)
    optimizer.init(model.trainable_parameters())

    def objective(ids, indices):
        ce, balance, _ = model.loss_terms(ids, indices if indices.size else None)
        return ce + aux_weight * balance, ce, balance

    value_and_grad = nn.value_and_grad(model, objective)

    fused = fused_optimizer and supports_fused_adamw(optimizer, model.trainable_parameters())

    def update(ids, indices):
        (_, ce, balance), grads = value_and_grad(ids, indices)
        if fused:
            # Same math as clip_grad_norm plus AdamW, in a few Metal kernels.
            model.update(clip_and_adamw(optimizer, grads, model.trainable_parameters(), clip_norm))
        else:
            grads, _ = optim.clip_grad_norm(grads, clip_norm)
            optimizer.update(model, grads)
        return ce, balance

    state = [model.state, optimizer.state]
    if compile_step:
        update = mx.compile(update, inputs=state, outputs=state)

    def validate(step):
        loss, shares = evaluate(model, val_blocks, batch_size, eval_batches)
        history.append((step, loss))
        print(f"Step {step:,} | val CE {loss:.4f} | expert share "
              f"{min(x.min() for x in shares):.3f}–{max(x.max() for x in shares):.3f}", flush=True)

    history = []
    param_count = sum(value.size for _, value in tree_flatten(model.trainable_parameters()))
    print(f"Trainable parameters: {param_count:,} | steps per epoch: {steps_per_epoch:,}")
    validate(0)
    warmup = max(1, min(200, steps // 10)) if warmup_steps is None else max(1, warmup_steps)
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
    stream = batches(train_blocks, batch_size, seed)
    timing_warmup = min(max(5, queue_depth), steps - 1)
    pending = 0
    elapsed = 0.0
    start = time.perf_counter()
    for step in range(steps):
        ids = next(stream)
        decay_fraction = max(0.0, (step / steps - decay_start) / (1 - decay_start))
        optimizer.learning_rate = lr * min(
            (step + 1) / warmup, 0.5 * (1 + math.cos(math.pi * decay_fraction))
        )
        indices = masks[step % len(masks)] if step < sample_steps else full
        ce, balance = update(ids, indices)
        pending += 1
        completed = step + 1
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
    print(f"{1000 * sec_per_step:.2f} ms/step | {tokens_per_step / sec_per_step:,.0f} tokens/s "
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
    train(model, train_blocks, val_blocks, steps=steps, batch_size=args.batch_size, lr=args.lr,
          eval_every=args.eval_every, eval_batches=args.eval_batches, seed=args.seed, compile_step=args.compile)
    save_checkpoint(model, args.output)
    print(f"Saved {args.output}")
    if args.generate:
        prompt = tokenizer.encode(args.generate, add_special_tokens=False).ids
        if not prompt:
            parser.error("--generate requires a nonempty prompt")
        print(tokenizer.decode(model.generate(mx.array([prompt]), new_tokens=20)[0].tolist()))


if __name__ == "__main__":
    main()
