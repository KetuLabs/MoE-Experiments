"""CUDA Graph training loops for TinyStories.

fit_packed: packed blocks, experts and routers only, frozen BF16 head.
fit_stories: right-padded story batches, full model, trainable tied head.
"""

import hashlib
from fractions import Fraction
from itertools import islice
from math import cos, pi
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from moe.compat import batched
from moe.kernels.frozen_loss import frozen_cross_entropy
from moe.losses import load_balance_loss


def _token_cache(source, stories, limit, tokenizer, part=""):
    """Cache the uninterrupted token stream: every story followed by EOS, as uint16.

    part names which documents of source the stream holds (e.g. "train"), so different
    splits of one file get different caches.
    """
    if len(tokenizer) > 65_536:
        raise ValueError("Packed training requires a 16-bit vocabulary")
    stat = source.stat()
    key = repr((source.name, stat.st_size, stat.st_mtime_ns, limit,
                tokenizer.name_or_path, tokenizer.eos_token_id) + ((part,) if part else ()))
    digest = hashlib.blake2s(key.encode(), digest_size=8).hexdigest()
    cache = source.parent / ".packed" / f"{source.stem}{'-' + part if part else ''}-{digest}.bin"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        print(f"Packing {source.name} into {cache.name}", flush=True)
        with NamedTemporaryFile(dir=cache.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                for group in batched(islice(stories, limit), 512):
                    ids = tokenizer(list(group), add_special_tokens=False, verbose=False).input_ids
                    tokens = [token for story in ids for token in (*story, tokenizer.eos_token_id)]
                    np.asarray(tokens, dtype=np.uint16).tofile(file)
                file.close()
                temporary.replace(cache)
            finally:
                temporary.unlink(missing_ok=True)
    return cache


def packed_blocks(source, stories, limit, tokenizer, context_length, part=""):
    """View the cached token stream as fixed-length blocks."""
    if context_length < 2:
        raise ValueError("Packed training requires context length ≥ 2")
    cache = _token_cache(source, stories, limit, tokenizer, part)
    length = cache.stat().st_size // (2 * context_length)
    if length == 0:
        return np.empty((0, context_length), dtype=np.uint16)
    return np.memmap(cache, dtype=np.uint16, mode="r", shape=(length, context_length))


def packed_stories(source, stories, limit, tokenizer):
    """Return (tokens, ends) for the cached stream; story i is tokens[ends[i-1]:ends[i]], EOS included.

    Uses the same cache as packed_blocks, so stage 2 needs no tokenizer. The story
    boundaries are indexed once and saved next to the cache.
    """
    cache = _token_cache(source, stories, limit, tokenizer)
    tokens = np.memmap(cache, dtype=np.uint16, mode="r")
    index = cache.with_suffix(".ends.npy")
    if not index.exists():
        eos, chunk = tokenizer.eos_token_id, 1 << 26
        ends = np.concatenate([np.flatnonzero(tokens[start:start + chunk] == eos) + (start + 1)
                               for start in range(0, len(tokens), chunk)] or [np.empty(0, np.int64)])
        with NamedTemporaryFile(dir=cache.parent, suffix=".npy", delete=False) as file:
            np.save(file, ends.astype(np.int64))
        Path(file.name).replace(index)
    return tokens, np.load(index)


def story_slabs(tokens, ends, order, batch_size, context_length, pad_id, device, slab=64):
    """Yield (ids, labels, scored) for right-padded batches of cached stories, in `order`.

    Matches _story_slabs on the same stories: each story plus EOS, truncated to
    context_length, padded with pad_id; padding and a short final batch's filler rows
    carry label -100.
    """
    order = np.asarray(order, dtype=np.int64)
    offsets = np.arange(context_length)
    for first in range(0, len(order), batch_size * slab):
        picked = order[first:first + batch_size * slab]
        picked = np.concatenate((picked, np.full(-len(picked) % batch_size, -1)))
        real = picked >= 0
        stop = np.where(real, ends[picked], 0)
        start = np.where(real & (picked > 0), ends[picked - 1], 0)
        valid = offsets < np.minimum(stop - start, context_length)[:, None]
        ids = np.where(valid, tokens[np.where(valid, start[:, None] + offsets, 0)], pad_id).astype(np.int64)
        labels = np.where(valid, ids, -100)
        scored = valid[:, 1:].reshape(-1, batch_size * (context_length - 1)).sum(1).tolist()
        ids, labels = (torch.from_numpy(t).pin_memory().to(device, non_blocking=True) for t in (ids, labels))
        yield from zip(ids.split(batch_size), labels.split(batch_size), scored)


class BalancedBlocks:
    """Equal numbers of blocks from several corpora, seen as one array of blocks.

    Each corpus contributes per_corpus blocks: a random subset of a larger corpus, or a
    smaller corpus repeated (in a fresh order each pass) until it fills its share.
    """

    def __init__(self, corpora, per_corpus, seed=0):
        rng = np.random.default_rng(seed)
        self.corpora = corpora
        self.rows = []
        for blocks in corpora:
            passes = -(-per_corpus // len(blocks))
            self.rows.append(np.concatenate([rng.permutation(len(blocks)) for _ in range(passes)])[:per_corpus])
        self.per_corpus = per_corpus
        self.shape = (len(corpora) * per_corpus, corpora[0].shape[1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, indices):
        corpus, position = np.divmod(np.asarray(indices), self.per_corpus)
        out = np.empty((len(corpus), self.shape[1]), dtype=np.uint16)
        for c, blocks in enumerate(self.corpora):
            chosen = corpus == c
            rows = self.rows[c][position[chosen]]
            order = np.argsort(rows)  # Read memory-mapped files in order.
            out[np.flatnonzero(chosen)[order]] = blocks[rows[order]]
        return out


def _batches(blocks, indices, batch_size, device):
    slab = batch_size * 64
    for start in range(0, len(indices), slab):
        tokens = blocks[indices[start:start + slab]].astype(np.int64)
        yield from torch.from_numpy(tokens).pin_memory().to(device, non_blocking=True).split(batch_size)


def _lr_scale(step, steps):
    """Learning-rate multiplier: linear warmup, flat, then cosine decay to 0 over the last 25%."""
    warmup = max(1, min(200, steps // 10))
    decay = max(0.0, ((step - 1) / steps - 0.75) / 0.25)
    return min(step / warmup, 0.5 * (1 + cos(pi * decay)))


def _track_balance(blocks, labels=None):
    """Hook every router to record a Switch-Transformer load-balancing loss per layer.

    Each layer's value is E * sum_e(share of tokens routed to e * mean router probability
    of e). It is 1 when tokens are spread evenly and grows as routing collapses. Returns
    (balance, hooks): balance[layer] is refreshed on every training forward pass.

    labels: the (B, T) tensor the caller refills before each step, -100 on padding; only the
    other positions count. The mask is built inside the hook so a replayed CUDA Graph
    recomputes it for every batch. None = no padding (packed blocks), every position counts.
    """
    balance = [None] * len(blocks)

    def track(layer):
        def hook(router, _args, output):
            if router.training:
                logits, _, choices = output
                if labels is not None:
                    balance[layer] = load_balance_loss(logits, choices, labels != -100)
                    return
                experts = logits.shape[-1]
                ids = torch.arange(experts, device=logits.device)
                shares = (choices.reshape(-1, 1) == ids).float().mean(0)
                balance[layer] = experts * (shares * logits.softmax(-1).mean((0, 1))).sum()
        return hook

    hooks = [block.mlp.router.register_forward_hook(track(layer)) for layer, block in enumerate(blocks)]
    return balance, hooks


class _GraphStep:
    """Run a few eager warmup steps, then capture one step and replay it.

    The fp32 projections (attention q/k/v and out) run on TF32 Tensor Cores inside
    the step only; validation and everything outside keeps full FP32 matmuls.
    """

    def __init__(self, update, stream):
        self.update = update
        self.stream = stream
        self.warmup = 3
        self.graph = None

    def _run(self):
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            return self.update()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def __call__(self):
        if self.warmup:
            self.warmup -= 1
            return self._run()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.loss = self._run()
        self.graph.replay()
        return self.loss


def fit_packed(model, train_blocks, val_blocks, *, batch_size, max_steps, learning_rate,
               eval_every, loss_sample_fraction, seed, validation_fn=None, balance_weight=0.01, epochs=1):
    """Train routers and experts on packed inputs, scoring every target for validation.

    epochs > 1 passes over the blocks that many times, each pass in a fresh order.
    """
    possible = len(train_blocks) * epochs // batch_size
    steps = min(max_steps, possible) if max_steps is not None else possible
    if steps < 1 or (validation_fn is None and not len(val_blocks)):
        raise ValueError("Packed training needs a full training batch and at least one validation block")
    if not 0 < loss_sample_fraction <= 1:
        raise ValueError("loss_sample_fraction must be in (0, 1]")

    context_length = train_blocks.shape[1]
    device = model.lm_head.weight.device
    if model.config.hidden_size != 64 or device.type != "cuda":
        raise ValueError("The packed backend requires 64-wide GPT-Neo on CUDA")
    rng = np.random.default_rng(seed)
    if epochs == 1:
        train_order = rng.choice(len(train_blocks), steps * batch_size, replace=False)
    else:
        passes = [rng.permutation(len(train_blocks)) for _ in range(epochs)]
        train_order = np.concatenate(passes)[:steps * batch_size]
    val_order = None if validation_fn is not None else np.arange(min(len(val_blocks), 50 * batch_size))
    sample_steps = steps // 2 if loss_sample_fraction < 1 else 0
    targets_per_step = batch_size * (context_length - 1)
    sampled_targets = max(1, int(targets_per_step * loss_sample_fraction))

    parameters = list(model.parameters())
    requires_grad = [p.requires_grad for p in parameters]
    blocks = model.transformer.h
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    balance, hooks = _track_balance(blocks)
    for block in blocks:
        block.mlp.requires_grad_(True)
        block.attn.attention.mask_free = True

    main_stream = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(main_stream)
    history = []

    try:
        with torch.cuda.stream(stream):
            head = model.lm_head.weight.detach().bfloat16().contiguous()
            trainable = [p for p in parameters if p.requires_grad]
            lr = torch.tensor(learning_rate, device=device)
            optimizer = torch.optim.AdamW(trainable, lr=lr, fused=True, capturable=True)
            static_ids = torch.zeros((batch_size, context_length), device=device, dtype=torch.long)
            selected = torch.empty(sampled_targets, device=device, dtype=torch.long)
            phases = Fraction(loss_sample_fraction).limit_denominator(100).denominator
            positions = torch.arange(sampled_targets, device=device) * targets_per_step // sampled_targets
            masks = (positions + torch.arange(phases, device=device)[:, None]) % targets_per_step

            def cross_entropy(ids, targets=None):
                features = model.transformer(input_ids=ids, use_cache=False).last_hidden_state
                hidden, labels = features[:, :-1].reshape(-1, 64), ids[:, 1:].reshape(-1)
                if targets is not None:
                    hidden, labels = hidden.index_select(0, targets), labels.index_select(0, targets)
                return frozen_cross_entropy(hidden, head, labels)

            def update(targets=None):
                optimizer.zero_grad(set_to_none=True)
                ce = cross_entropy(static_ids, targets)
                (ce + balance_weight * torch.stack(balance).mean()).backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                return ce.detach()

            @torch.no_grad()
            def evaluate():
                model.eval()
                if validation_fn is not None:
                    for block in blocks:
                        block.attn.attention.mask_free = False
                    loss = validation_fn()
                    for block in blocks:
                        block.attn.attention.mask_free = True
                    model.train()
                    return loss
                total = torch.zeros((), device=device)
                for ids in _batches(val_blocks, val_order, batch_size, device):
                    total += cross_entropy(ids) * len(ids)
                model.train()
                return total.item() / len(val_order)

            sampled = _GraphStep(lambda: update(selected), stream)
            full = _GraphStep(update, stream)
            eval_every = eval_every or max(1, steps // 10)
            window_loss = torch.zeros((), device=device)
            train_seconds = 0.0
            window_steps, scored = 0, 0
            model.train()
            print(f"Packed CUDA training | {steps:,} steps | {batch_size * context_length:,} input tokens/step"
                  f" | scoring {sampled_targets:,}/{targets_per_step:,} targets for {sample_steps:,} steps",
                  flush=True)
            started = perf_counter()
            for step, ids in enumerate(_batches(train_blocks, train_order, batch_size, device), 1):
                static_ids.copy_(ids)
                lr.fill_(learning_rate * _lr_scale(step, steps))
                if step <= sample_steps:
                    selected.copy_(masks[(step - 1) % phases])
                    window_loss += sampled()
                    scored += sampled_targets
                else:
                    window_loss += full()
                    scored += targets_per_step
                window_steps += 1
                if step == 1 or step % eval_every == 0 or step == steps:
                    train_loss = window_loss.item() / window_steps
                    train_seconds += perf_counter() - started
                    val_loss = evaluate()
                    history.append((step, train_loss, val_loss))
                    print(f"Step {step:>5} | train loss {train_loss:.4f} | val loss {val_loss:.4f}"
                          f" | {step * batch_size * context_length / train_seconds:,.0f} input tok/s"
                          f" | {scored / train_seconds:,.0f} scored tok/s", flush=True)
                    window_loss.zero_()
                    window_steps = 0
                    started = perf_counter()
    finally:
        main_stream.wait_stream(stream)
        for handle in hooks:
            handle.remove()
        for block in blocks:
            block.attn.attention.mask_free = False
        for param, enabled in zip(parameters, requires_grad):
            param.requires_grad_(enabled)
        model.eval()
    return history


def _story_slabs(rows, tokenizer, batch_size, context_length, device, slab=64):
    """Yield (ids, labels, tokens) for fixed-shape, right-padded story batches.

    Every batch is padded to (batch_size, context_length); a short final batch gets
    extra all-padding rows. Padding positions carry label -100, so the mean loss over
    real targets matches batches padded only to their longest story.
    """
    for group in batched(rows, batch_size * slab):
        batch = tokenizer([story + tokenizer.eos_token for story in group], padding="max_length",
                          truncation=True, max_length=context_length, padding_side="right",
                          return_tensors="pt")
        ids, mask = batch.input_ids, batch.attention_mask
        missing = -len(ids) % batch_size
        if missing:
            ids = torch.cat((ids, ids.new_full((missing, context_length), tokenizer.pad_token_id)))
            mask = torch.cat((mask, mask.new_zeros((missing, context_length))))
        labels = ids.masked_fill(mask == 0, -100)
        tokens = mask[:, 1:].reshape(-1, batch_size * (context_length - 1)).sum(1).tolist()
        ids, labels = (t.pin_memory().to(device, non_blocking=True) for t in (ids, labels))
        yield from zip(ids.split(batch_size), labels.split(batch_size), tokens)


def fit_stories(model, slabs, *, batch_size, context_length, learning_rate, eval_every, validation_fn,
                steps=None, balance_weight=0.0):
    """Train every parameter on padded story batches, replaying one CUDA Graph per step.

    slabs yields (ids, labels, scored) batches from story_slabs or _story_slabs.

    With steps given, the learning rate warms up, stays flat, then decays to 0 by cosine
    over the last 25% of steps; without it the rate stays constant. balance_weight > 0
    adds the same load-balancing loss as fit_packed, over real (non-padding) tokens only.

    Same objective and optimizer settings as train.fit(backend="triton"). Right padding
    under a causal mask means no real token attends to padding, so attention ignores
    the padding mask and uses the mask-free head-dim-4 kernel.
    """
    from moe.kernels.loss import linear_cross_entropy

    device = model.lm_head.weight.device
    if device.type != "cuda":
        raise ValueError("fit_stories requires a CUDA model")
    attention = [block.attn.attention for block in model.transformer.h]

    def set_mask_free(enabled):
        for module in attention:
            module.mask_free = enabled

    main_stream = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(main_stream)
    history = []
    set_mask_free(True)
    hooks = []
    try:
        with torch.cuda.stream(stream):
            trainable = [p for p in model.parameters() if p.requires_grad]
            lr = torch.tensor(learning_rate, device=device)
            optimizer = torch.optim.AdamW(trainable, lr=lr, fused=True, capturable=True)
            static_ids = torch.zeros((batch_size, context_length), device=device, dtype=torch.long)
            static_labels = torch.full_like(static_ids, -100)
            balance = []
            if balance_weight:
                balance, hooks = _track_balance(model.transformer.h, static_labels)

            def update():
                optimizer.zero_grad(set_to_none=True)
                features = model.transformer(input_ids=static_ids, use_cache=False).last_hidden_state
                hidden = features[:, :-1].reshape(-1, features.shape[-1])
                loss = linear_cross_entropy(hidden, model.lm_head.weight, static_labels[:, 1:].flatten())
                objective = loss + balance_weight * torch.stack(balance).mean() if balance else loss
                objective.backward()
                optimizer.step()
                return loss.detach()

            step_fn = _GraphStep(update, stream)
            window_loss = torch.zeros((), device=device)
            window_tokens = total_tokens = 0

            def record(step):
                set_mask_free(False)
                val_loss = validation_fn()
                set_mask_free(True)
                model.train()
                train_loss = window_loss.item() / window_tokens
                elapsed = perf_counter() - started
                history.append((step, train_loss, val_loss))
                print(f"Step {step:>5} | train loss {train_loss:.3f} | val loss {val_loss:.3f}"
                      f" | {total_tokens / elapsed:,.0f} tok/s | {elapsed:.1f}s elapsed", flush=True)

            print(f"Training on {device} (CUDA Graph) | batch size {batch_size}"
                  f" | evaluating every {eval_every} steps", flush=True)
            model.train()
            started = perf_counter()
            step = 0
            for step, (ids, labels, tokens) in enumerate(slabs, 1):
                static_ids.copy_(ids)
                static_labels.copy_(labels)
                if steps:
                    lr.fill_(learning_rate * _lr_scale(step, steps))
                window_loss += step_fn() * tokens
                window_tokens += tokens
                total_tokens += tokens
                if step == 1 or step % eval_every == 0:
                    record(step)
                    window_loss.zero_()
                    window_tokens = 0
            if window_tokens:
                record(step)
    finally:
        main_stream.wait_stream(stream)
        for handle in hooks:
            handle.remove()
        set_mask_free(False)
        model.eval()
    return history
