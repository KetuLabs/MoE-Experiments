"""Record which experts every token is routed to, and knock experts out.

Shapes: N = real (non-padding) tokens, L = layers, k = experts per token.
"""

from contextlib import contextmanager
from itertools import islice

import numpy as np
import torch
import torch.nn.functional as F

from train import DATA_DIR, documents

CONTEXT_LENGTH = 256


def load_documents(name, limit):
    """Documents from data/<name>.txt, e.g. "TinyStories-valid" or "python"."""
    # The first TinyStories-valid story is a fragment; dropping the first document everywhere is harmless.
    return list(islice(documents(DATA_DIR / f"{name}.txt"), 1, limit + 1))


def encode(docs, tokenizer, **options):
    """Tokenize like training does: end each document with EOS, truncate, pad on the right."""
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer([doc + tokenizer.eos_token for doc in docs], padding=True, padding_side="right",
                     truncation=True, max_length=CONTEXT_LENGTH, return_tensors="pt", **options)


@torch.no_grad()
def record_routing(model, tokenizer, docs, batch_size=16):
    """Run the documents through the model and log the routing of every real token.

    Returns arrays with one row per token, in document order:
        token, position, doc  (N,)
        next_loss             (N,) loss of predicting the following token (NaN at a document's end)
        experts, weights      (N, L, k) chosen experts, best first, and their mixing weights
        num_experts           (L,)
    """
    device = next(model.parameters()).device
    blocks = model.transformer.h
    encoded = encode(docs, tokenizer)
    captured = {}

    def capture(layer):
        def hook(_router, _inputs, output):
            captured[layer] = output[1:]  # (weights, experts)
        return hook

    handles = [block.mlp.router.register_forward_hook(capture(i)) for i, block in enumerate(blocks)]
    was_training = model.training
    model.eval()
    columns = {name: [] for name in ("token", "position", "doc", "next_loss", "experts", "weights")}
    try:
        for start in range(0, len(docs), batch_size):
            ids = encoded.input_ids[start:start + batch_size].to(device)
            mask = encoded.attention_mask[start:start + batch_size].to(device)
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
            loss = F.pad(loss.masked_fill(mask[:, 1:] == 0, torch.nan), (0, 1), value=torch.nan)

            keep = mask.bool()
            position = torch.arange(ids.shape[1], device=device).expand_as(ids)
            doc = (start + torch.arange(len(ids), device=device))[:, None].expand_as(ids)
            weights = torch.stack([captured[i][0] for i in range(len(blocks))], dim=2)  # (B, T, L, k)
            experts = torch.stack([captured[i][1] for i in range(len(blocks))], dim=2)
            for name, value in zip(columns, (ids, position, doc, loss, experts, weights)):
                columns[name].append(value[keep].cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    result = {name: np.concatenate(parts) for name, parts in columns.items()}
    result["num_experts"] = np.array([block.mlp.num_experts for block in blocks])
    return result


@contextmanager
def ablate(model, layer, expert):
    """Knock one expert out of a layer: tokens that chose it fall back to their next-best expert.

    (A layer whose k equals its expert count keeps the knocked-out expert with weight 0.)
    """
    router = model.transformer.h[layer].mlp.router

    def hook(router, _inputs, output):
        logits = output[0].clone()
        logits[..., expert] = -torch.inf
        top_logits, top_idx = torch.topk(logits, router.k, dim=-1)
        return logits, torch.softmax(top_logits, dim=-1), top_idx

    handle = router.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
