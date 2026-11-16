"""Full-vocabulary cross-entropy for a frozen 64-wide BF16 head."""

import torch

from moe.kernels.loss import _loss_parts


class _FrozenLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets):
        x = hidden.to(torch.bfloat16).contiguous()
        losses, _, grad = _loss_parts(x, weight, targets, None, ctx.needs_input_grad[0])
        count = targets.ne(-100).sum()
        ctx.save_for_backward(grad, count)
        return losses.sum() / count

    @staticmethod
    def backward(ctx, upstream):
        dx, count = ctx.saved_tensors
        return (dx * (upstream / count.clamp_min(1))).to(dx.dtype), None, None


def frozen_cross_entropy(hidden, weight, targets):
    """Compute loss and dX using the cached, frozen BF16 weight matrix."""
    if not torch.is_grad_enabled():
        hidden = hidden.detach()
    return _FrozenLoss.apply(hidden, weight, targets.contiguous())
