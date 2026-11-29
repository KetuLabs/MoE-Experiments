"""Fast MoE training on CUDA with the Triton kernels: `python -m moe.fast_train`."""

from itertools import islice
from random import Random
from time import perf_counter

import numpy as np
import torch
from dotenv import load_dotenv
from transformers import AutoTokenizer, GPTNeoConfig, GPTNeoForCausalLM

from moe.compat import batched
from moe.data import DATA_DIR, HELD_OUT, documents
from moe.model import Mixture, replace_mlps, save_checkpoint

MODEL_NAME = "roneneldan/TinyStories-1M"
TOKENIZER_NAME = "EleutherAI/gpt-neo-125M"
FROM_PRETRAINED = True
MOE = dict(experts_per_layer=[4, 2, 4, 4, 8, 4, 4, 2], k=2, hidden_dim=None)

TRAIN_SAMPLES = 1_000  # Stories to read. None uses the full split.
VAL_SAMPLES = 64
MAX_STEPS = None  # Optional cap on optimizer updates.
BATCH_SIZE = 2
CONTEXT_LENGTH = 256
LEARNING_RATE = 3e-4
LOG_EVERY = 50
BACKEND = "torch"  # CUDA options are "triton", "triton_graphed" and "triton_packed".
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_PATH = "checkpoints/tinystories_moe.pt"


def stories(split):
    yield from documents(f"TinyStories-{split}")


def batches(split, samples, tokenizer, batch_size, context_length):
    rows = stories(split)
    if split == "valid":
        next(rows)  # The original files split one story across train and validation.
    yield from _story_batches(islice(rows, samples), tokenizer, batch_size, context_length)


def _story_batches(rows, tokenizer, batch_size, context_length):
    for group in batched(rows, batch_size):
        batch = tokenizer(
            [story + tokenizer.eos_token for story in group],
            padding=True,
            truncation=True,
            max_length=context_length,
            return_tensors="pt",
        )
        batch["labels"] = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
        yield batch


def causal_loss(model, batch, backend):
    if backend == "torch":
        return model(**batch, use_cache=False).loss

    from moe.kernels.loss import linear_cross_entropy

    features = model.transformer(
        input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False,
    ).last_hidden_state
    hidden = features[:, :-1].reshape(-1, features.shape[-1])
    return linear_cross_entropy(hidden, model.lm_head.weight, batch.labels[:, 1:].flatten())


@torch.no_grad()
def validation_loss(model, val_batches, device, backend="torch"):
    model.eval()
    total_loss = total_tokens = 0
    for batch in val_batches:
        tokens = batch.attention_mask[:, 1:].sum().item()
        total_loss += causal_loss(model, batch.to(device), backend).item() * tokens
        total_tokens += tokens
    return total_loss / total_tokens


def held_out_loss(model, tokenizer, val_samples=VAL_SAMPLES, batch_size=BATCH_SIZE,
                  context_length=CONTEXT_LENGTH, backend="torch"):
    """Mean next-token loss on the first val_samples validation stories.

    The dense baseline and the MoE use this same function, so they are scored on the
    exact same stories and tokens.
    """
    tokenizer.pad_token = tokenizer.eos_token
    device = next(model.parameters()).device
    held_out = batches("valid", val_samples, tokenizer, batch_size, context_length)
    return validation_loss(model, held_out, device, backend)


def _set_training_backend(model, backend):
    use_triton = backend == "triton"
    for module in model.modules():
        if isinstance(module, Mixture):
            module.use_triton = use_triton
        elif getattr(module, "use_triton_attention", False):
            module.use_triton_attention = use_triton
    if use_triton:
        from moe.kernels.attention import install_triton_attention

        install_triton_attention(model)


def _corpus_blocks(corpus, train_samples, val_samples, tokenizer, context_length):
    """(train, validation) packed blocks of one corpus."""
    from moe.packed_train import packed_blocks

    if corpus == "TinyStories":
        train = packed_blocks(DATA_DIR / "TinyStories-train.txt", stories("train"),
                              train_samples, tokenizer, context_length)
        val = packed_blocks(DATA_DIR / "TinyStories-valid.txt", islice(stories("valid"), 1, None),
                            val_samples, tokenizer, context_length)
        return train, val
    # The analysis reads documents 1..HELD_OUT (document 0 is skipped), so training starts after them.
    source = DATA_DIR / f"{corpus}.txt"
    train = packed_blocks(source, islice(documents(corpus), HELD_OUT + 1, None),
                          train_samples, tokenizer, context_length, part="train")
    val = packed_blocks(source, islice(documents(corpus), 1, HELD_OUT + 1),
                        None, tokenizer, context_length, part="held-out")
    return train, val


def fit(
    model,
    tokenizer,
    *,
    train_samples=TRAIN_SAMPLES,
    val_samples=VAL_SAMPLES,
    max_steps=MAX_STEPS,
    batch_size=BATCH_SIZE,
    context_length=CONTEXT_LENGTH,
    learning_rate=LEARNING_RATE,
    log_every=LOG_EVERY,
    eval_every=None,
    backend=BACKEND,
    loss_sample_fraction=1.0,
    train_rows=None,
    validation_fn=None,
    balance_weight=0.01,
    corpus="TinyStories",
    epochs=1,
    blocks_per_corpus=None,
):
    """Train the MoE. corpus picks the text: "TinyStories" or one of data.DOMAINS.

    corpus can also be a list of corpora, trained on together in equal amounts:
    blocks_per_corpus blocks of context_length tokens from each (see BalancedBlocks).

    For a domain, its first HELD_OUT documents (the ones the expert analysis reads) are the
    validation set and are never trained on. Only the triton_packed backend, which trains the
    experts and routers with the rest of the model frozen, supports domains and epochs > 1.
    """
    if (corpus != "TinyStories" or epochs != 1 or blocks_per_corpus) and backend != "triton_packed":
        raise ValueError("Other corpora and epochs > 1 need backend='triton_packed'")
    tokenizer.pad_token = tokenizer.eos_token
    device = next(model.parameters()).device
    if backend not in ("torch", "triton", "triton_graphed", "triton_packed"):
        raise ValueError(f"Unknown training backend: {backend}")
    if backend != "torch" and device.type != "cuda":
        raise ValueError("The Triton training backend requires a CUDA model")
    if backend == "triton_packed":
        from moe.packed_train import fit_packed

        if isinstance(corpus, str):
            train_blocks, val_blocks = _corpus_blocks(corpus, train_samples, val_samples, tokenizer, context_length)
        else:
            from moe.packed_train import BalancedBlocks

            parts = [_corpus_blocks(name, train_samples, HELD_OUT, tokenizer, context_length) for name in corpus]
            train_blocks = BalancedBlocks([train for train, _ in parts], blocks_per_corpus, seed=SEED)
            # fit_packed validates on its first 50 batches of blocks, so take an equal slice of each corpus.
            share = 50 * batch_size // len(corpus)
            val_blocks = np.concatenate([np.asarray(val[:share]) for _, val in parts])
        if validation_fn is not None:
            val_blocks = None
        _set_training_backend(model, "triton")
        return fit_packed(model, train_blocks, val_blocks, batch_size=batch_size, max_steps=max_steps,
                          learning_rate=learning_rate, eval_every=eval_every,
                          loss_sample_fraction=loss_sample_fraction, seed=SEED, validation_fn=validation_fn,
                          balance_weight=balance_weight, epochs=epochs)
    if backend == "triton_graphed":
        from moe.packed_train import _story_slabs, fit_stories

        if train_rows is None:
            train_rows = islice(stories("train"), train_samples)
        if validation_fn is None:
            def validation_fn():
                held_out = batches("valid", val_samples, tokenizer, batch_size, context_length)
                return validation_loss(model, held_out, device, "triton")
        _set_training_backend(model, "triton")
        slabs = _story_slabs(train_rows, tokenizer, batch_size, context_length, device)
        return fit_stories(model, slabs, batch_size=batch_size, context_length=context_length,
                           learning_rate=learning_rate, eval_every=eval_every or log_every,
                           validation_fn=validation_fn)
    _set_training_backend(model, backend)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, fused=True if backend == "triton" else None,
    )
    if train_rows is None:
        train_rows = islice(stories("train"), train_samples)
    train_batches = _story_batches(train_rows, tokenizer, batch_size, context_length)
    report_every = log_every if eval_every is None else eval_every
    history = []
    started = perf_counter()
    total_tokens = 0

    def evaluate():
        if validation_fn is not None:
            return validation_fn()
        val_batches = batches("valid", val_samples, tokenizer, batch_size, context_length)
        return validation_loss(model, val_batches, device, backend)

    def record_loss(step, train_loss):
        val_loss = evaluate()
        elapsed = perf_counter() - started
        history.append((step, train_loss, val_loss))
        print(
            f"Step {step:>5} | train loss {train_loss:.3f} | val loss {val_loss:.3f}"
            f" | {total_tokens / elapsed:,.0f} tok/s | {elapsed:.1f}s elapsed",
            flush=True,
        )

    if eval_every is not None:
        print(f"Training on {device} ({backend}) | batch size {batch_size} | evaluating every {eval_every} steps",
              flush=True)
    model.train()
    loss_sum = window_tokens = 0
    for step, batch in enumerate(islice(train_batches, max_steps), start=1):
        tokens = batch.attention_mask[:, 1:].sum().item()
        optimizer.zero_grad()
        loss = causal_loss(model, batch.to(device), backend)
        loss.backward()
        optimizer.step()
        if eval_every is None:
            if step == 1 or step % report_every == 0:
                print(f"Step {step} | train loss {loss.item():.3f}", flush=True)
            continue

        loss_sum += loss.item() * tokens
        window_tokens += tokens
        total_tokens += tokens
        if step == 1 or step % report_every == 0:
            record_loss(step, loss_sum / window_tokens)
            loss_sum = window_tokens = 0
            model.train()

    if eval_every is None:
        print(f"Validation loss {evaluate():.3f}")
    elif window_tokens:
        record_loss(step, loss_sum / window_tokens)
    model.eval()
    return history


def fit_hybrid(
    model, tokenizer, moe, *, train_samples=None, val_samples=VAL_SAMPLES,
    batch_size=BATCH_SIZE, context_length=CONTEXT_LENGTH, unfrozen_fraction=0.05,
    frozen_learning_rate=LEARNING_RATE, unfrozen_learning_rate=3e-5,
    frozen_eval_every=2_000, unfrozen_eval_every=200, balance_weight=0.01,
    frozen_checkpoint="checkpoints/tinystories_moe_frozen.pt", checkpoint=CHECKPOINT_PATH,
):
    """Run a packed experts-only pass followed by full-model tuning on a shuffled subset.

    Both stages use the load-balancing loss (scaled by balance_weight) and a warmup,
    flat, then cosine-decay learning-rate schedule.
    """
    if not 0 < unfrozen_fraction <= 1:
        raise ValueError("unfrozen_fraction must be in (0, 1]")

    device = next(model.parameters()).device

    def evaluate():
        return held_out_loss(model, tokenizer, val_samples, batch_size, context_length, "triton")

    options = dict(batch_size=batch_size, context_length=context_length, validation_fn=evaluate)
    print("Stage 1/2 | Frozen backbone, full next-token scoring", flush=True)
    frozen = fit(model, tokenizer, train_samples=train_samples, backend="triton_packed",
                 learning_rate=frozen_learning_rate, eval_every=frozen_eval_every,
                 balance_weight=balance_weight, **options)
    if frozen_checkpoint is not None:
        save_checkpoint(model, moe, tokenizer.name_or_path, frozen_checkpoint)

    # Stage 2 reads its stories from stage 1's token cache instead of re-tokenizing them.
    from moe.packed_train import fit_stories, packed_stories, story_slabs

    tokens, ends = packed_stories(DATA_DIR / "TinyStories-train.txt", stories("train"), train_samples, tokenizer)
    count = len(ends)
    rng = Random(SEED)
    subset = sorted(rng.sample(range(count), max(1, int(count * unfrozen_fraction))))
    rng.shuffle(subset)

    print(f"Stage 2/2 | Full model, {len(subset):,} shuffled stories ({unfrozen_fraction:.1%})", flush=True)
    model.requires_grad_(True)
    _set_training_backend(model, "triton")
    slabs = story_slabs(tokens, ends, subset, batch_size, context_length, tokenizer.eos_token_id, device)
    unfrozen = fit_stories(model, slabs, batch_size=batch_size, context_length=context_length,
                           learning_rate=unfrozen_learning_rate, eval_every=unfrozen_eval_every,
                           validation_fn=evaluate, steps=-(-len(subset) // batch_size),
                           balance_weight=balance_weight)
    if checkpoint is not None:
        save_checkpoint(model, moe, tokenizer.name_or_path, checkpoint)

    print(f"Held-out loss | frozen {frozen[-1][2]:.4f} | hybrid {unfrozen[-1][2]:.4f}", flush=True)
    unfreeze_step = frozen[-1][0]
    history = frozen + [(unfreeze_step + step, train_loss, val_loss) for step, train_loss, val_loss in unfrozen]
    return history, unfreeze_step


def plot_losses(history, unfreeze_step=None):
    if not history:
        return
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    steps, train_losses, val_losses = zip(*history)
    _, ax = plt.subplots(figsize=(5, 2.5), layout="constrained")
    ax.plot(steps, train_losses, marker="o", label="Train")
    ax.plot(steps, val_losses, marker="s", label="Validation")
    if unfreeze_step is not None:
        ax.axvline(unfreeze_step, color="0.4", linestyle="--", label="Unfreeze")
    ax.set(xlabel="Optimizer step", ylabel="Loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    plt.show()


def main():
    load_dotenv()
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    if FROM_PRETRAINED:
        model = GPTNeoForCausalLM.from_pretrained(MODEL_NAME)
    else:
        model = GPTNeoForCausalLM(GPTNeoConfig.from_pretrained(MODEL_NAME))
    replace_mlps(model, **MOE).to(DEVICE)
    fit(model, tokenizer, backend=BACKEND)
    save_checkpoint(model, MOE, TOKENIZER_NAME, CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
