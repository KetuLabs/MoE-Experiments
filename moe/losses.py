"""Router losses and expert-load statistics, computed over real (non-padding) tokens only.

Hooks record each router's (logits, choices) during the forward pass; the losses are computed
afterwards with the batch's attention_mask. Shapes: B batch, T length, E experts, k slots.
"""

import math

import torch
import torch.nn.functional as F

from moe.model import Mixture


class RouterRecorder:
    """Keep every MoE router's latest (logits, choices). Register before torch.compile."""

    def __init__(self, model):
        self.routers = [module.router for module in model.modules() if isinstance(module, Mixture)]
        self.outputs = [None] * len(self.routers)
        self.hooks = [router.register_forward_hook(self._hook(i)) for i, router in enumerate(self.routers)]

    def _hook(self, i):
        def hook(_router, _args, output):
            logits, _, choices = output
            self.outputs[i] = (logits, choices)
        return hook

    def __len__(self):
        return len(self.routers)

    def clear(self):
        self.outputs = [None] * len(self.routers)

    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.clear()


def _flat(logits, choices, mask):
    experts = logits.shape[-1]
    weight = mask.reshape(-1, 1).to(torch.float32)                  # (N, 1): 1 = real token
    return logits.reshape(-1, experts).float(), choices.reshape(-1, choices.shape[-1]), weight


def load_balance_loss(logits, choices, mask):
    """Switch-Transformer load balancing for one layer: E * sum_e(share of choices e gets * mean prob of e).

    1.0 when real tokens are spread evenly, up to E when they all go to one expert. The shares
    carry no gradient; the router learns through the mean probabilities. Same value as
    packed_train._track_balance on unpadded input.
    """
    logits, choices, weight = _flat(logits, choices, mask)
    experts, tokens = logits.shape[-1], weight.sum().clamp_min(1)
    shares = (F.one_hot(choices, experts).sum(1).float() * weight).sum(0) / (tokens * choices.shape[-1])
    probs = (logits.softmax(-1) * weight).sum(0) / tokens
    return experts * (shares * probs).sum()


def router_z_loss(logits, mask):
    """ST-MoE router z-loss for one layer: mean over real tokens of logsumexp(logits)^2."""
    weight = mask.reshape(-1).to(torch.float32)
    lse = torch.logsumexp(logits.reshape(-1, logits.shape[-1]).float(), -1)
    return (lse.square() * weight).sum() / weight.sum().clamp_min(1)


def router_losses(recorder, mask):
    """(load balance, z-loss), each averaged over the MoE layers of the last forward pass."""
    balance = torch.stack([load_balance_loss(logits, choices, mask) for logits, choices in recorder.outputs])
    z = torch.stack([router_z_loss(logits, mask) for logits, _ in recorder.outputs])
    return balance.mean(), z.mean()


def expert_counts(recorder, mask):
    """Per layer, how many (real token, slot) choices each expert received in the last forward pass."""
    counts = []
    for logits, choices in recorder.outputs:
        _, choices, weight = _flat(logits, choices, mask)
        counts.append((F.one_hot(choices, logits.shape[-1]).sum(1).float() * weight).sum(0))
    return counts


def load_summary(counts):
    """Expert-usage health from expert_counts summed over a dataset.

    shares: per layer, the fraction of choices each expert got.
    load_entropy: mean over layers of entropy(shares) / log(E); 1 = perfectly even.
    min_expert_share: smallest share times E over all layers; 1 = even, 0 = an expert never used.
    """
    shares = [(c / c.sum().clamp_min(1)).tolist() for c in counts]
    if not shares:
        return {"shares": [], "load_entropy": float("nan"), "min_expert_share": float("nan")}
    entropies = [-sum(p * math.log(p) for p in layer if p > 0) / math.log(len(layer)) for layer in shares]
    return {
        "shares": shares,
        "load_entropy": sum(entropies) / len(entropies),
        "min_expert_share": min(min(layer) * len(layer) for layer in shares),
    }
