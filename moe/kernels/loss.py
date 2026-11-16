"""Fused language-model loss for a 64-wide GPT-Neo vocabulary head.

The logits are never materialized. Pass one streams vocabulary tiles through registers,
keeping an online log-sum-exp and the probability-weighted head rows that give dX.
For a trainable (tied) head, pass two recomputes each logit tile against the final
log-sum-exp and accumulates dW = (softmax - onehot)^T X per vocabulary tile.

Rows labelled -100 are moved behind the scored rows first, so padding costs nothing.
Logits are rounded to BF16, matching F.cross_entropy on (x.bf16() @ w.bf16().T).float().
"""

import torch
import triton
import triton.language as tl

FEATURES = 64


@triton.jit
def _partials(x, weight, count, peaks, sums, numerators, rows, vocab: tl.constexpr,
              chunk: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr,
              with_grad: tl.constexpr, has_count: tl.constexpr):
    block, part = tl.program_id(0), tl.program_id(1)
    limit = rows
    if has_count:
        limit = tl.load(count)
    if block * bm < limit:
        row = block * bm + tl.arange(0, bm)
        cols = tl.arange(0, bn)
        features = tl.arange(0, 64)
        a = tl.load(x + row[:, None] * 64 + features[None, :], row[:, None] < rows, 0)
        peak = tl.full((bm,), float("-inf"), tl.float32)
        total = tl.full((bm,), 0.0, tl.float32)
        numerator = tl.full((bm, 64), 0.0, tl.float32)

        # Merge vocabulary tiles in registers and keep a weighted sum of the head rows for dX.
        for start in range(0, tl.minimum(chunk, vocab - part * chunk), bn):
            token = part * chunk + start + cols
            b = tl.load(weight + token[:, None] * 64 + features[None, :], token[:, None] < vocab, 0)
            dots = tl.dot(a, tl.trans(b)).to(tl.bfloat16).to(tl.float32)
            dots = tl.where(token[None, :] < vocab, dots, float("-inf"))
            new_peak = tl.maximum(peak, tl.max(dots, 1))
            scale = tl.exp(peak - new_peak)
            prob = tl.exp(dots - new_peak[:, None])
            total = total * scale + tl.sum(prob, 1)
            if with_grad:
                numerator = tl.dot(prob.to(tl.bfloat16), b, numerator * scale[:, None])
            peak = new_peak

        index = part * rows + row
        tl.store(peaks + index, peak, row < rows)
        tl.store(sums + index, total, row < rows)
        if with_grad:
            tl.store(numerators + index[:, None] * 64 + features[None, :], numerator, row[:, None] < rows)


@triton.jit
def _merge(x, weight, targets, count, peaks, sums, numerators, losses, lse_out, grad, rows,
           parts: tl.constexpr, block: tl.constexpr, with_grad: tl.constexpr, has_count: tl.constexpr):
    row = tl.program_id(0)
    feature = tl.arange(0, 64)
    target = tl.load(targets + row).to(tl.int32)
    valid = target != -100
    if has_count:
        valid &= row < tl.load(count)
    part = tl.arange(0, block)
    index = part * rows + row
    local = tl.load(peaks + index, (part < parts) & valid, float("-inf"))
    peak = tl.where(valid, tl.max(local, 0), 0.0)
    scale = tl.exp(local - peak)
    total = tl.sum(scale * tl.load(sums + index, (part < parts) & valid, 0), 0)
    w = tl.load(weight + target * 64 + feature, valid, 0).to(tl.float32)
    h = tl.load(x + row * 64 + feature).to(tl.float32)
    target_score = tl.sum(h * w, 0).to(tl.bfloat16).to(tl.float32)
    lse = peak + tl.log(total)
    tl.store(losses + row, tl.where(valid, lse - target_score, 0))
    tl.store(lse_out + row, lse)
    if with_grad:
        value = tl.load(numerators + index[:, None] * 64 + feature[None, :],
                        (part[:, None] < parts) & valid, 0)
        dx = tl.sum(scale[:, None] * value, 0) / total - w
        tl.store(grad + row * 64 + feature, tl.where(valid, dx, 0))


@triton.jit
def _head_grad(x, weight, targets, lse, count, d_weight, vocab: tl.constexpr,
               bm: tl.constexpr, bn: tl.constexpr):
    """dW[v] = sum over scored rows of (softmax[row, v] - [v == target]) * x[row]."""
    col = tl.program_id(0) * bn + tl.arange(0, bn)
    live = col < vocab
    features = tl.arange(0, 64)
    b = tl.load(weight + col[:, None] * 64 + features[None, :], live[:, None], 0)
    acc = tl.zeros((bn, 64), tl.float32)
    scored = tl.load(count)
    for start in range(0, scored, bm):
        row = start + tl.arange(0, bm)
        valid = row < scored
        a = tl.load(x + row[:, None] * 64 + features[None, :], valid[:, None], 0)
        target = tl.load(targets + row, valid, -100).to(tl.int32)
        row_lse = tl.load(lse + row, valid, 0.0)
        dots = tl.dot(a, tl.trans(b)).to(tl.bfloat16).to(tl.float32)
        g = tl.exp(dots - row_lse[:, None]) - (col[None, :] == target[:, None]).to(tl.float32)
        g = tl.where(valid[:, None] & (target != -100)[:, None] & live[None, :], g, 0.0)
        acc = tl.dot(tl.trans(g.to(tl.bfloat16)), a, acc)
    tl.store(d_weight + col[:, None] * 64 + features[None, :], acc, live[:, None])


def _loss_parts(x, head, targets, count, need_dx):
    """Run pass one. Returns per-row losses, log-sum-exp, and dX (or None)."""
    rows = x.shape[0]
    vocab = head.shape[0]
    chunk, bm, bn = 4096, 64, 128
    parts = triton.cdiv(vocab, chunk)
    has_count = count is not None
    peaks = x.new_empty((parts, rows), dtype=torch.float32)
    sums = torch.empty_like(peaks)
    numerators = x.new_empty((parts, rows, 64), dtype=torch.float32) if need_dx else None
    grad = x.new_empty((rows, 64), dtype=torch.float32) if need_dx else None
    losses = x.new_empty(rows, dtype=torch.float32)
    lse = torch.empty_like(losses)
    _partials[(triton.cdiv(rows, bm), parts)](
        x, head, count, peaks, sums, numerators, rows, vocab, chunk, bm, bn, need_dx, has_count,
    )
    _merge[(rows,)](
        x, head, targets, count, peaks, sums, numerators, losses, lse, grad, rows,
        parts, triton.next_power_of_2(parts), need_dx, has_count,
    )
    return losses, lse, grad


class _LinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets):
        need_hidden, need_weight, _ = ctx.needs_input_grad
        invalid = targets.eq(-100)
        order = torch.argsort(invalid.to(torch.uint8), stable=True)  # scored rows first
        scored = (targets.numel() - invalid.sum()).to(torch.int32).reshape(1)
        x = hidden.index_select(0, order).to(torch.bfloat16)
        labels = targets.index_select(0, order)
        head = weight.to(torch.bfloat16)
        losses, lse, dx = _loss_parts(x, head, labels, scored, need_hidden)

        d_hidden = d_weight = None
        if need_hidden:
            d_hidden = torch.empty_like(hidden).index_copy_(0, order, dx.to(hidden.dtype))
        if need_weight:
            vocab = weight.shape[0]
            bm, bn = 64, 64
            d_weight = weight.new_empty((vocab, FEATURES), dtype=torch.float32)
            _head_grad[(triton.cdiv(vocab, bn),)](x, head, labels, lse, scored, d_weight, vocab, bm, bn,
                                                  num_warps=4, num_stages=2)
        count = scored.reshape(())
        ctx.save_for_backward(d_hidden, d_weight, count)
        ctx.weight_dtype = weight.dtype
        return losses.sum() / count

    @staticmethod
    def backward(ctx, grad):
        d_hidden, d_weight, count = ctx.saved_tensors
        scale = grad.float() / count.clamp_min(1)
        if d_hidden is not None:
            d_hidden = (d_hidden * scale).to(d_hidden.dtype)
        if d_weight is not None:
            d_weight = (d_weight * scale).to(ctx.weight_dtype)
        return d_hidden, d_weight, None


def linear_cross_entropy(hidden, weight, targets):
    """Mean cross-entropy of hidden @ weight.T over targets != -100, with dX and dW."""
    if hidden.shape[-1] != FEATURES:
        raise ValueError(f"linear_cross_entropy supports {FEATURES}-wide features")
    if not torch.is_grad_enabled():
        hidden, weight = hidden.detach(), weight.detach()
    return _LinearCrossEntropy.apply(hidden.contiguous(), weight, targets.contiguous())
