"""Unscaled causal attention for GPT-Neo's four-channel heads.

causal_attention: FP32, accepts an additive padding mask (validation, padded batches).
head_dim4_attention: no mask, for packed blocks or right-padded batches where the causal
mask already hides every padding position from real tokens.
"""

from types import MethodType

import torch
from torch.nn import functional as F
from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoSelfAttention
import triton
import triton.language as tl


@triton.jit
def _scores(q, k, mask, bh, qi, kj, length, window, heads: tl.constexpr,
            mb, mh: tl.constexpr, mq, mk: tl.constexpr,
            has_mask: tl.constexpr):
    causal = (qi[:, None] >= kj[None, :]) & (qi[:, None] - kj[None, :] < window)
    score = tl.sum(q[:, None, :] * k[None, :, :], 2)
    score = tl.where(causal, score, -3.4028234663852886e38)
    if has_mask:
        pos = bh // heads * mb + bh % heads * mh + qi[:, None] * mq + kj[None, :] * mk
        score += tl.load(mask + pos, (qi[:, None] < length) & (kj[None, :] < length), 0)
    return tl.where(kj[None, :] < length, score, float("-inf")), causal


@triton.jit
def _attention(qkv, mask, out, peak_out, inv_out, length, window, heads: tl.constexpr,
               mb, mh: tl.constexpr, mq, mk: tl.constexpr,
               has_mask: tl.constexpr, tile: tl.constexpr, time: tl.constexpr):
    bh = tl.program_id(0)
    qi = tl.program_id(1) * tile + tl.arange(0, tile)
    kj = tl.arange(0, time)
    d = tl.arange(0, 4)
    base = qkv + bh * 3 * length * 4
    q = tl.load(base + qi[:, None] * 4 + d[None, :], qi[:, None] < length, 0)
    k = tl.load(base + (length + kj[:, None]) * 4 + d[None, :], kj[:, None] < length, 0)
    v = tl.load(base + (2 * length + kj[:, None]) * 4 + d[None, :], kj[:, None] < length, 0)
    scores, _ = _scores(q, k, mask, bh, qi, kj, length, window, heads, mb, mh, mq, mk, has_mask)
    peak = tl.max(scores, 1)
    unnorm = tl.exp(scores - peak[:, None])
    inv = 1.0 / tl.sum(unnorm, 1)
    y = tl.sum(unnorm[:, :, None] * v[None, :, :], 1) * inv[:, None]
    row = bh * length + qi
    tl.store(out + row[:, None] * 4 + d[None, :], y, qi[:, None] < length)
    tl.store(peak_out + row, peak, qi < length)
    tl.store(inv_out + row, inv, qi < length)


@triton.jit
def _attention_backward_q(qkv, mask, out, peak_in, inv_in, dy, dqkv, deltas,
                          length, window, heads: tl.constexpr, mb, mh: tl.constexpr,
                          mq, mk: tl.constexpr, has_mask: tl.constexpr,
                          tile: tl.constexpr, time: tl.constexpr):
    bh = tl.program_id(0)
    qi = tl.program_id(1) * tile + tl.arange(0, tile)
    kj = tl.arange(0, time)
    d = tl.arange(0, 4)
    base = qkv + bh * 3 * length * 4
    q = tl.load(base + qi[:, None] * 4 + d[None, :], qi[:, None] < length, 0)
    k = tl.load(base + (length + kj[:, None]) * 4 + d[None, :], kj[:, None] < length, 0)
    v = tl.load(base + (2 * length + kj[:, None]) * 4 + d[None, :], kj[:, None] < length, 0)
    row = bh * length + qi
    grad = tl.load(dy + row[:, None] * 4 + d[None, :], qi[:, None] < length, 0)
    y = tl.load(out + row[:, None] * 4 + d[None, :], qi[:, None] < length, 0)
    peak = tl.load(peak_in + row, qi < length, 0)
    inv = tl.load(inv_in + row, qi < length, 0)
    delta = tl.sum(grad * y, 1)
    scores, causal = _scores(q, k, mask, bh, qi, kj, length, window, heads, mb, mh, mq, mk, has_mask)
    p = tl.exp(scores - peak[:, None]) * inv[:, None]
    dp = tl.sum(grad[:, None, :] * v[None, :, :], 2)
    ds = tl.where(causal, p * (dp - delta[:, None]), 0)
    dq = tl.sum(ds[:, :, None] * k[None, :, :], 1)
    tl.store(dqkv + (bh * 3 * length + qi[:, None]) * 4 + d[None, :], dq, qi[:, None] < length)
    tl.store(deltas + row, delta, qi < length)


@triton.jit
def _attention_backward_kv(qkv, mask, peak_in, inv_in, dy, dqkv, deltas,
                           length, window, heads: tl.constexpr, mb, mh: tl.constexpr,
                           mq, mk: tl.constexpr, has_mask: tl.constexpr,
                           tile: tl.constexpr, time: tl.constexpr):
    bh = tl.program_id(0)
    qi = tl.arange(0, time)
    kj = tl.program_id(1) * tile + tl.arange(0, tile)
    d = tl.arange(0, 4)
    base = qkv + bh * 3 * length * 4
    q = tl.load(base + qi[:, None] * 4 + d[None, :], qi[:, None] < length, 0)
    k = tl.load(base + (length + kj[:, None]) * 4 + d[None, :], kj[:, None] < length, 0)
    v = tl.load(base + (2 * length + kj[:, None]) * 4 + d[None, :], kj[:, None] < length, 0)
    row = bh * length + qi
    grad = tl.load(dy + row[:, None] * 4 + d[None, :], qi[:, None] < length, 0)
    peak = tl.load(peak_in + row, qi < length, 0)
    inv = tl.load(inv_in + row, qi < length, 0)
    delta = tl.load(deltas + row, qi < length, 0)
    scores, causal = _scores(q, k, mask, bh, qi, kj, length, window, heads, mb, mh, mq, mk, has_mask)
    p = tl.where(qi[:, None] < length, tl.exp(scores - peak[:, None]) * inv[:, None], 0)
    dp = tl.sum(grad[:, None, :] * v[None, :, :], 2)
    ds = tl.where(causal, p * (dp - delta[:, None]), 0)
    dk = tl.sum(ds[:, :, None] * q[:, None, :], 0)
    dv = tl.sum(p[:, :, None] * grad[:, None, :], 0)
    target = dqkv + (bh * 3 * length + length + kj[:, None]) * 4 + d[None, :]
    tl.store(target, dk, kj[:, None] < length)
    tl.store(target + length * 4, dv, kj[:, None] < length)


def _launch_args(qkv, mask, window):
    batch, heads, _, length, _ = qkv.shape
    tile = 4
    strides = tuple(s if n > 1 else 0 for s, n in zip(mask.stride(), mask.shape)) if mask is not None else (0,) * 4
    return (batch * heads, triton.cdiv(length, tile)), (
        length, window, heads, *strides, mask is not None, tile, triton.next_power_of_2(length),
    )


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, mask, window):
        batch, heads, _, length, channels = qkv.shape
        out = qkv.new_empty((batch, heads, length, channels))
        peak = qkv.new_empty((batch, heads, length))
        inv = torch.empty_like(peak)
        grid, args = _launch_args(qkv, mask, window)
        _attention[grid](qkv, mask, out, peak, inv, *args)
        ctx.save_for_backward(qkv, mask, out, peak, inv)
        ctx.window = window
        return out

    @staticmethod
    def backward(ctx, grad):
        qkv, mask, out, peak, inv = ctx.saved_tensors
        dqkv = torch.empty_like(qkv)
        deltas = torch.empty_like(peak)
        grid, args = _launch_args(qkv, mask, ctx.window)
        grad = grad.contiguous()
        _attention_backward_q[grid](qkv, mask, out, peak, inv, grad, dqkv, deltas, *args)
        _attention_backward_kv[grid](qkv, mask, peak, inv, grad, dqkv, deltas, *args)
        return dqkv, None, None


def causal_attention(qkv, mask, window):
    """Apply attention to contiguous (batch, heads, 3, time, 4) projections."""
    return _Attention.apply(qkv, mask, window)


# Mask-free path: Tensor Core q.k and p.v. TF32 is ~7x more accurate than the BF16
# FlashAttention path it replaces; "tf32x3" reproduces FP32 results (used by the tests).
PRECISION = "tf32"
BLOCK_Q = 32
BLOCK_K = 32
WARPS = 2


@triton.jit
def _channels(ptr, rows, stride, length):
    """Load rows of four channels, zero-padded to 16 for Tensor Core shapes."""
    d = tl.arange(0, 16)
    return tl.load(ptr + rows[:, None] * stride + d[None, :], (rows[:, None] < length) & (d[None, :] < 4), 0.0)


@triton.jit
def _visible4(qi, kj, length, window):
    return (qi[:, None] >= kj[None, :]) & (qi[:, None] - kj[None, :] < window) & (kj[None, :] < length)


@triton.jit
def _forward(qkv, out, lse, length, window, H: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
             precision: tl.constexpr):
    bh, block = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    stride = 12 * H
    base = qkv + b * length * stride + h * 4
    qi = block * BQ + tl.arange(0, BQ)
    q = _channels(base, qi, stride, length) * 1.4426950408889634  # base-2 softmax
    m = tl.full((BQ,), float("-inf"), tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, 16), tl.float32)
    lo = tl.maximum(block * BQ - window + 1, 0) // BK * BK
    hi = tl.minimum((block + 1) * BQ, length)
    for start in range(lo, hi, BK):
        kj = start + tl.arange(0, BK)
        k = _channels(base + 4 * H, kj, stride, length)
        v = _channels(base + 8 * H, kj, stride, length)
        s = tl.where(_visible4(qi, kj, length, window), tl.dot(q, tl.trans(k), input_precision=precision),
                     float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l = l * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision=precision)
        m = m_new
    d = tl.arange(0, 16)
    live = qi < length
    tl.store(out + (b * length + qi[:, None]) * 4 * H + h * 4 + d[None, :], acc / l[:, None],
             live[:, None] & (d[None, :] < 4))
    tl.store(lse + bh * length + qi, m + tl.log2(l), live)


@triton.jit
def _backward_q(qkv, out, dout, lse, delta, dqkv, length, window, H: tl.constexpr,
                BQ: tl.constexpr, BK: tl.constexpr, precision: tl.constexpr):
    bh, block = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    stride = 12 * H
    base = qkv + b * length * stride + h * 4
    qi = block * BQ + tl.arange(0, BQ)
    live = qi < length
    q = _channels(base, qi, stride, length) * 1.4426950408889634
    o_base = b * length * 4 * H + h * 4
    g = _channels(dout + o_base, qi, 4 * H, length)
    dd = tl.sum(g * _channels(out + o_base, qi, 4 * H, length), 1)
    tl.store(delta + bh * length + qi, dd, live)
    row_lse = tl.load(lse + bh * length + qi, live, 0.0)
    dq = tl.zeros((BQ, 16), tl.float32)
    lo = tl.maximum(block * BQ - window + 1, 0) // BK * BK
    hi = tl.minimum((block + 1) * BQ, length)
    for start in range(lo, hi, BK):
        kj = start + tl.arange(0, BK)
        k = _channels(base + 4 * H, kj, stride, length)
        v = _channels(base + 8 * H, kj, stride, length)
        s = tl.dot(q, tl.trans(k), input_precision=precision)
        p = tl.where(_visible4(qi, kj, length, window), tl.exp2(s - row_lse[:, None]), 0.0)
        dp = tl.dot(g, tl.trans(v), input_precision=precision)
        dq = tl.dot(p * (dp - dd[:, None]), k, dq, input_precision=precision)
    d = tl.arange(0, 16)
    tl.store(dqkv + b * length * stride + h * 4 + qi[:, None] * stride + d[None, :], dq,
             live[:, None] & (d[None, :] < 4))


@triton.jit
def _backward_kv(qkv, dout, lse, delta, dqkv, length, window, H: tl.constexpr,
                 BQ: tl.constexpr, BK: tl.constexpr, precision: tl.constexpr):
    bh, block = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    stride = 12 * H
    base = qkv + b * length * stride + h * 4
    kj = block * BK + tl.arange(0, BK)
    k = _channels(base + 4 * H, kj, stride, length) * 1.4426950408889634
    v = _channels(base + 8 * H, kj, stride, length)
    o_base = b * length * 4 * H + h * 4
    dk = tl.zeros((BK, 16), tl.float32)
    dv = tl.zeros((BK, 16), tl.float32)
    lo = block * BK // BQ * BQ
    hi = tl.minimum((block + 1) * BK - 1 + window, length)
    for start in range(lo, hi, BQ):
        qi = start + tl.arange(0, BQ)
        live = qi < length
        q = _channels(base, qi, stride, length)
        g = _channels(dout + o_base, qi, 4 * H, length)
        row_lse = tl.load(lse + bh * length + qi, live, 0.0)
        dd = tl.load(delta + bh * length + qi, live, 0.0)
        # Transposed tiles: rows are keys, columns are queries.
        st = tl.dot(k, tl.trans(q), input_precision=precision)
        visible = tl.trans(_visible4(qi, kj, length, window)) & live[None, :]
        pt = tl.where(visible, tl.exp2(st - row_lse[None, :]), 0.0)
        dv = tl.dot(pt, g, dv, input_precision=precision)
        dpt = tl.dot(v, tl.trans(g), input_precision=precision)
        dk = tl.dot(pt * (dpt - dd[None, :]), q, dk, input_precision=precision)
    d = tl.arange(0, 16)
    target = dqkv + b * length * stride + h * 4 + kj[:, None] * stride + d[None, :]
    mask = (kj[:, None] < length) & (d[None, :] < 4)
    tl.store(target + 4 * H, dk, mask)
    tl.store(target + 8 * H, dv, mask)


class _HeadDim4Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, window):
        batch, length, _, heads, _ = qkv.shape
        out = qkv.new_empty((batch, length, heads, 4))
        lse = qkv.new_empty((batch * heads, length))
        _forward[(batch * heads, triton.cdiv(length, BLOCK_Q))](
            qkv, out, lse, length, window, heads, BLOCK_Q, BLOCK_K, PRECISION, num_warps=WARPS)
        ctx.save_for_backward(qkv, out, lse)
        ctx.window, ctx.precision = window, PRECISION
        return out

    @staticmethod
    def backward(ctx, grad):
        qkv, out, lse = ctx.saved_tensors
        batch, length, _, heads, _ = qkv.shape
        grad = grad.contiguous()
        dqkv = torch.empty_like(qkv)
        delta = torch.empty_like(lse)
        args = (length, ctx.window, heads, BLOCK_Q, BLOCK_K, ctx.precision)
        _backward_q[(batch * heads, triton.cdiv(length, BLOCK_Q))](
            qkv, out, grad, lse, delta, dqkv, *args, num_warps=WARPS)
        _backward_kv[(batch * heads, triton.cdiv(length, BLOCK_K))](
            qkv, grad, lse, delta, dqkv, *args, num_warps=WARPS)
        return dqkv, None


def head_dim4_attention(qkv, window):
    """Unscaled causal (optionally windowed) attention.

    qkv: (batch, time, 3, heads, 4) FP32, the fused q/k/v projection.
    Returns (batch, time, heads, 4).
    """
    return _HeadDim4Attention.apply(qkv.contiguous(), window)


def _gptneo_forward(self, hidden_states, attention_mask=None, layer_past=None, use_cache=False,
                    output_attentions=False, **kwargs):
    if (
        not self.use_triton_attention or not hidden_states.is_cuda or hidden_states.dtype != torch.float32
        or torch.is_autocast_enabled("cuda") or self.head_dim != 4
        or (hidden_states.shape[1] > 512 and not self.mask_free)
        or layer_past is not None or use_cache or output_attentions or (self.training and self.attn_dropout.p)
    ):
        return GPTNeoSelfAttention.forward(
            self, hidden_states, attention_mask, layer_past, use_cache, output_attentions, **kwargs,
        )

    batch, length, width = hidden_states.shape
    weight = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight))
    qkv = F.linear(hidden_states, weight).view(batch, length, 3, self.num_heads, 4)
    window = self.config.window_size if self.attention_type == "local" else length
    if self.mask_free:
        out = head_dim4_attention(qkv, window).view(batch, length, width)
    else:
        y = causal_attention(qkv.permute(0, 3, 2, 1, 4).contiguous(), attention_mask, window)
        out = y.transpose(1, 2).reshape(batch, length, width)
    return self.resid_dropout(self.out_proj(out)), None


def install_triton_attention(model):
    # Replace the call path on the existing modules, retaining their parameter names and identities.
    for block in model.transformer.h:
        attention = block.attn.attention
        if type(attention) is GPTNeoSelfAttention:
            attention.use_triton_attention = True
            attention.mask_free = False
            attention.forward = MethodType(_gptneo_forward, attention)
