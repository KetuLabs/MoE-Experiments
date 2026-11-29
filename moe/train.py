"""A small plain-PyTorch trainer for the MoE. Runs anywhere: CPU, CUDA or Apple MPS."""

from itertools import islice

import torch

from moe.compat import batched
from moe.model import Mixture

CONTEXT_LENGTH = 256


def batches(docs, tokenizer, batch_size, context_length=CONTEXT_LENGTH):
    """Tokenize documents into padded batches; padding is excluded from the loss."""
    tokenizer.pad_token = tokenizer.eos_token
    for group in batched(docs, batch_size):
        batch = tokenizer([doc + tokenizer.eos_token for doc in group], padding=True, truncation=True,
                          max_length=context_length, return_tensors="pt")
        batch["labels"] = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
        yield batch


def train(model, tokenizer, docs, steps, batch_size=16, learning_rate=1e-3, experts_only=True, log_every=250):
    """Train on `steps` batches of `docs`. experts_only freezes everything but the MoE layers.

    Returns the training loss of every step.
    """
    device = next(model.parameters()).device
    model.requires_grad_(not experts_only)
    for module in model.modules():
        if isinstance(module, Mixture):
            module.requires_grad_(True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)

    model.train()
    losses = []
    for step, batch in enumerate(islice(batches(docs, tokenizer, batch_size), steps), start=1):
        loss = model(**batch.to(device), use_cache=False).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step == 1 or step % log_every == 0:
            print(f"step {step:>5} | loss {loss.item():.3f}", flush=True)
    model.eval()
    model.requires_grad_(True)
    return losses


@torch.no_grad()
def evaluate(model, tokenizer, docs, batch_size=16):
    """Mean next-token loss over the real (non-padding) tokens of `docs`."""
    device = next(model.parameters()).device
    model.eval()
    total = count = 0
    for batch in batches(docs, tokenizer, batch_size):
        tokens = (batch.labels[:, 1:] != -100).sum().item()
        total += model(**batch.to(device), use_cache=False).loss.item() * tokens
        count += tokens
    return total / count
