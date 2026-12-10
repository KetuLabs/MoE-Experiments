"""Fused sparse-expert forward and backward for GPT-Neo MoE layers.

OUT OF DATE: these kernels implement the old expert (Linear -> GELU -> LayerNorm -> Linear).
moe.model.Expert is now Linear -> GELU (tanh) -> Linear, so routed_experts refuses to run
until the kernels are updated. The router kernel (route) is unaffected.

Routes (token, slot) are sorted by expert. One kernel per tile of routes gathers the
token rows and runs up projection -> GELU -> LayerNorm -> down projection without
leaving registers. The backward recomputes the hidden activations instead of storing
them, and derives the LayerNorm and down-projection parameter gradients from one
reduction per expert.

Shapes: N tokens, k slots, R = N * k routes, E experts, C input width,
H hidden width, D output width.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# Tensor Core inputs for expert matmuls (accumulation is always FP32).
# "bf16" is fastest; "tf32x3" reproduces FP32 results and is used by the tests.
PRECISION = "bf16"
BLOCK_ROWS = 32   # routes per tile in the row kernels
WARPS = 4
PARAM_ROWS = 64   # routes per step in the parameter-gradient reduction
SPLITS = 16  # row splits per expert in that reduction


@triton.jit
def _count_routes(choices, histogram, routes, blocks, block: tl.constexpr):
    group, expert = tl.program_id(0), tl.program_id(1)
    row = group * block + tl.arange(0, block)
    match = tl.load(choices + row, row < routes, -1) == expert
    tl.store(histogram + expert * blocks + group, tl.sum(match.to(tl.int32), 0))


@triton.jit
def _pack_routes(choices, histogram, order, offsets, routes, num_experts: tl.constexpr, blocks,
                 block: tl.constexpr, expert_tile: tl.constexpr, group_tile: tl.constexpr):
    group, expert = tl.program_id(0), tl.program_id(1)
    es = tl.arange(0, expert_tile)
    groups = tl.arange(0, group_tile)
    counts = tl.load(histogram + es[:, None] * blocks + groups[None, :],
                     (es[:, None] < num_experts) & (groups[None, :] < blocks), 0)
    preceding = (es[:, None] < expert) | ((es[:, None] == expert) & (groups[None, :] < group))
    start = tl.sum(tl.sum(tl.where(preceding, counts, 0), 1), 0)
    row = group * block + tl.arange(0, block)
    match = tl.load(choices + row, row < routes, -1) == expert
    pos = start + tl.cumsum(match.to(tl.int32), 0) - 1
    tl.store(order + pos, row, match)
    if group == 0:
        tl.store(offsets + expert, start)
        if expert == 0:
            tl.store(offsets + num_experts, routes)


def _pack(choices, num_experts):
    """Return route ids sorted by expert, and each expert's [start, end) offsets."""
    routes = choices.numel()
    block = 256
    blocks = triton.cdiv(routes, block)
    histogram = choices.new_empty((num_experts, blocks), dtype=torch.int32)
    order = choices.new_empty(routes, dtype=torch.int32)
    offsets = choices.new_empty(num_experts + 1, dtype=torch.int32)
    grid = (blocks, num_experts)
    _count_routes[grid](choices, histogram, routes, blocks, block)
    _pack_routes[grid](choices, histogram, order, offsets, routes, num_experts, blocks, block,
                       triton.next_power_of_2(num_experts), triton.next_power_of_2(blocks))
    return order, offsets


@triton.jit
def _mm(a, b, acc, precision: tl.constexpr):
    if precision == "bf16":
        return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc)
    else:
        return tl.dot(a, b, acc, input_precision=precision)


@triton.jit
def _tile_rows(offsets, tile, E: tl.constexpr, EB: tl.constexpr, BM: tl.constexpr):
    """Map a tile id to (expert, sorted rows, valid). Tiles never straddle experts."""
    es = tl.arange(0, EB)
    live = es < E
    starts = tl.load(offsets + es, live, 0)
    ends = tl.load(offsets + es + 1, live, 0)
    tiles = tl.cdiv(ends - starts, BM)
    expert = tl.sum((live & (tile >= tl.cumsum(tiles, 0))).to(tl.int32), 0)
    first = tl.sum(tl.where(es < expert, tiles, 0), 0)
    start = tl.sum(tl.where(es == expert, starts, 0), 0)
    end = tl.sum(tl.where(es == expert, ends, 0), 0)
    rows = start + (tile - first) * BM + tl.arange(0, BM)
    return expert, rows, rows < end


@triton.jit
def _hidden(xs, expert, w_up, b_up, c, h, C: tl.constexpr, H: tl.constexpr,
            eps: tl.constexpr, precision: tl.constexpr):
    """Up projection, GELU, and LayerNorm statistics for one tile of rows."""
    hm = h < H
    w1 = tl.load(w_up + expert * H * C + h[:, None] * C + c[None, :],
                 hm[:, None] & (c[None, :] < C), 0.0)
    z = _mm(xs, tl.trans(w1), None, precision)
    z += tl.load(b_up + expert * H + h, hm, 0.0)[None, :]
    a = tl.where(hm[None, :], z * 0.5 * (1.0 + libdevice.erf(z * 0.7071067811865476)), 0.0)
    centered = tl.where(hm[None, :], a - (tl.sum(a, 1) / H)[:, None], 0.0)
    inv = tl.rsqrt(tl.sum(centered * centered, 1) / H + eps)
    return z, centered * inv[:, None], inv, w1


@triton.jit
def _experts_forward(x, order, offsets, w_up, b_up, gamma, beta, w_down, b_down, y,
                     k: tl.constexpr, C: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                     CB: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr,
                     E: tl.constexpr, EB: tl.constexpr, BM: tl.constexpr,
                     eps: tl.constexpr, precision: tl.constexpr):
    expert, rows, valid = _tile_rows(offsets, tl.program_id(0), E, EB, BM)
    if expert < E:
        c, h, d = tl.arange(0, CB), tl.arange(0, HB), tl.arange(0, DB)
        hm, dm = h < H, d < D
        route = tl.load(order + rows, valid, 0)
        xs = tl.load(x + (route // k)[:, None] * C + c[None, :], valid[:, None] & (c[None, :] < C), 0.0)
        _, n, _, _ = _hidden(xs, expert, w_up, b_up, c, h, C, H, eps, precision)
        hidden = n * tl.load(gamma + expert * H + h, hm, 0.0)[None, :]
        hidden += tl.load(beta + expert * H + h, hm, 0.0)[None, :]
        w2 = tl.load(w_down + expert * D * H + d[:, None] * H + h[None, :], dm[:, None] & hm[None, :], 0.0)
        out = _mm(hidden, tl.trans(w2), None, precision)
        out += tl.load(b_down + expert * D + d, dm, 0.0)[None, :]
        tl.store(y + route[:, None] * D + d[None, :], out, valid[:, None] & dm[None, :])


@triton.jit
def _experts_backward_rows(x, weights, order, offsets, w_up, b_up, gamma, w_down, y, grad,
                           d_weights, dx_routes, normed, dz,
                           k: tl.constexpr, C: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                           CB: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr,
                           E: tl.constexpr, EB: tl.constexpr, BM: tl.constexpr,
                           eps: tl.constexpr, precision: tl.constexpr, need_dx: tl.constexpr):
    expert, rows, valid = _tile_rows(offsets, tl.program_id(0), E, EB, BM)
    if expert < E:
        c, h, d = tl.arange(0, CB), tl.arange(0, HB), tl.arange(0, DB)
        hm, dm = h < H, d < D
        route = tl.load(order + rows, valid, 0)
        token = route // k
        xs = tl.load(x + token[:, None] * C + c[None, :], valid[:, None] & (c[None, :] < C), 0.0)
        z, n, inv, w1 = _hidden(xs, expert, w_up, b_up, c, h, C, H, eps, precision)

        # Combine step: out[token] = sum over slots of weight * y.
        out_mask = valid[:, None] & dm[None, :]
        upstream = tl.load(grad + token[:, None] * D + d[None, :], out_mask, 0.0)
        routed = tl.load(y + route[:, None] * D + d[None, :], out_mask, 0.0)
        tl.store(d_weights + route, tl.sum(upstream * routed, 1), valid)
        dy = upstream * tl.load(weights + route, valid, 0.0)[:, None]

        w2 = tl.load(w_down + expert * D * H + d[:, None] * H + h[None, :], dm[:, None] & hm[None, :], 0.0)
        dn = _mm(dy, w2, None, precision) * tl.load(gamma + expert * H + h, hm, 0.0)[None, :]
        da = dn - (tl.sum(dn, 1) / H)[:, None] - n * (tl.sum(dn * n, 1) / H)[:, None]
        slope = 0.5 * (1.0 + libdevice.erf(z * 0.7071067811865476))
        slope += z * 0.3989422804014327 * tl.exp(-0.5 * z * z)
        dz_tile = tl.where(hm[None, :], da * inv[:, None] * slope, 0.0)

        hidden_mask = valid[:, None] & hm[None, :]
        tl.store(normed + rows[:, None] * H + h[None, :], n, hidden_mask)
        tl.store(dz + rows[:, None] * H + h[None, :], dz_tile, hidden_mask)
        if need_dx:
            dx = _mm(dz_tile, w1, None, precision)
            tl.store(dx_routes + route[:, None] * C + c[None, :], dx, valid[:, None] & (c[None, :] < C))


@triton.jit
def _experts_backward_params(x, weights, order, offsets, grad, normed, dz,
                             part_up, part_bias_up, part_m, part_bias_down,
                             k: tl.constexpr, C: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                             CB: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr,
                             E: tl.constexpr, splits: tl.constexpr, BM: tl.constexpr,
                             precision: tl.constexpr):
    """Per-expert row reductions, split over rows: dz^T x and dy^T normed."""
    expert, split, which = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(offsets + expert)
    end = tl.load(offsets + expert + 1)
    per_split = tl.cdiv(tl.cdiv(end - start, BM), splits)
    first = start + split * per_split * BM
    c, h, d = tl.arange(0, CB), tl.arange(0, HB), tl.arange(0, DB)
    hm, dm = h < H, d < D
    slot = split * E + expert
    if which == 0:
        acc_up = tl.zeros((HB, CB), tl.float32)
        bias_up_sum = tl.zeros((HB,), tl.float32)
        for i in range(per_split):
            rows = first + i * BM + tl.arange(0, BM)
            valid = rows < end
            route = tl.load(order + rows, valid, 0)
            xs = tl.load(x + (route // k)[:, None] * C + c[None, :], valid[:, None] & (c[None, :] < C), 0.0)
            g = tl.load(dz + rows[:, None] * H + h[None, :], valid[:, None] & hm[None, :], 0.0)
            acc_up = _mm(tl.trans(g), xs, acc_up, precision)
            bias_up_sum += tl.sum(g, 0)
        tl.store(part_up + slot * HB * CB + h[:, None] * CB + c[None, :], acc_up)
        tl.store(part_bias_up + slot * HB + h, bias_up_sum)
    else:
        acc_m = tl.zeros((DB, HB), tl.float32)
        bias_down_sum = tl.zeros((DB,), tl.float32)
        for i in range(per_split):
            rows = first + i * BM + tl.arange(0, BM)
            valid = rows < end
            route = tl.load(order + rows, valid, 0)
            dy = tl.load(grad + (route // k)[:, None] * D + d[None, :], valid[:, None] & dm[None, :], 0.0)
            dy *= tl.load(weights + route, valid, 0.0)[:, None]
            n = tl.load(normed + rows[:, None] * H + h[None, :], valid[:, None] & hm[None, :], 0.0)
            acc_m = _mm(tl.trans(dy), n, acc_m, precision)
            bias_down_sum += tl.sum(dy, 0)
        tl.store(part_m + slot * DB * HB + d[:, None] * HB + h[None, :], acc_m)
        tl.store(part_bias_down + slot * DB + d, bias_down_sum)


@triton.jit
def _experts_finalize(part_up, part_bias_up, part_m, part_bias_down, gamma, beta, w_down,
                      d_up, d_bias_up, d_gamma, d_beta, d_down, d_bias_down,
                      C: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                      CB: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr,
                      E: tl.constexpr, splits: tl.constexpr, HT: tl.constexpr):
    """Sum the splits. With M = dy^T normed and b = sum(dy):
    dW_down = M * gamma + b beta^T,  d_gamma = colsum(W_down * M),  d_beta = b W_down."""
    expert, part = tl.program_id(0), tl.program_id(1)
    h = part * HT + tl.arange(0, HT)
    c, d = tl.arange(0, CB), tl.arange(0, DB)
    hm, dm, cm = h < H, d < D, c < C
    up = tl.zeros((HT, CB), tl.float32)
    bias_up = tl.zeros((HT,), tl.float32)
    m = tl.zeros((DB, HT), tl.float32)
    bias_down = tl.zeros((DB,), tl.float32)
    for s in tl.static_range(splits):
        slot = s * E + expert
        up += tl.load(part_up + slot * HB * CB + h[:, None] * CB + c[None, :])
        bias_up += tl.load(part_bias_up + slot * HB + h)
        m += tl.load(part_m + slot * DB * HB + d[:, None] * HB + h[None, :])
        bias_down += tl.load(part_bias_down + slot * DB + d)
    tl.store(d_up + expert * H * C + h[:, None] * C + c[None, :], up, hm[:, None] & cm[None, :])
    tl.store(d_bias_up + expert * H + h, bias_up, hm)
    g = tl.load(gamma + expert * H + h, hm, 0.0)
    b = tl.load(beta + expert * H + h, hm, 0.0)
    w2 = tl.load(w_down + expert * D * H + d[:, None] * H + h[None, :], dm[:, None] & hm[None, :], 0.0)
    tl.store(d_down + expert * D * H + d[:, None] * H + h[None, :],
             m * g[None, :] + bias_down[:, None] * b[None, :], dm[:, None] & hm[None, :])
    tl.store(d_gamma + expert * H + h, tl.sum(w2 * m, 0), hm)
    tl.store(d_beta + expert * H + h, tl.sum(w2 * bias_down[:, None], 0), hm)
    if part == 0:
        tl.store(d_bias_down + expert * D + d, bias_down, dm)


@triton.jit
def _sum_slots(src, weights, out, tokens, k: tl.constexpr, W: tl.constexpr, WB: tl.constexpr,
               BT: tl.constexpr, weighted: tl.constexpr):
    """out[t] = sum_j (weights[t*k+j] *) src[t*k+j]."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.arange(0, WB)
    live = t < tokens
    mask = live[:, None] & (col[None, :] < W)
    acc = tl.zeros((BT, WB), tl.float32)
    for j in tl.static_range(k):
        route = t * k + j
        value = tl.load(src + route[:, None] * W + col[None, :], mask, 0.0)
        if weighted:
            value *= tl.load(weights + route, live, 0.0)[:, None]
        acc += value
    tl.store(out + t[:, None] * W + col[None, :], acc, mask)


def _sum_by_token(src, weights, tokens, k, width):
    out = src.new_empty((tokens, width))
    block = 32
    _sum_slots[(triton.cdiv(tokens, block),)](src, weights, out, tokens, k, width,
                                              triton.next_power_of_2(width), block, weights is not None)
    return out


class _Experts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, order, offsets, k, w_up, b_up, gamma, beta, w_down, b_down, eps):
        tokens, width = x.shape
        num_experts, hidden, _ = w_up.shape
        out_width = w_down.shape[1]
        dims = (k, width, hidden, out_width, *map(triton.next_power_of_2, (width, hidden, out_width)))
        routed = x.new_empty((order.numel(), out_width))
        tiles = triton.cdiv(order.numel(), BLOCK_ROWS) + num_experts
        _experts_forward[(tiles,)](x, order, offsets, w_up, b_up, gamma, beta, w_down, b_down, routed,
                                   *dims, num_experts, triton.next_power_of_2(num_experts), BLOCK_ROWS,
                                   eps, PRECISION, num_warps=WARPS)
        ctx.save_for_backward(x, weights, order, offsets, w_up, b_up, gamma, beta, w_down, routed)
        ctx.dims, ctx.eps, ctx.precision = dims, eps, PRECISION
        return _sum_by_token(routed, weights, tokens, k, out_width)

    @staticmethod
    def backward(ctx, grad):
        x, weights, order, offsets, w_up, b_up, gamma, beta, w_down, routed = ctx.saved_tensors
        dims, precision = ctx.dims, ctx.precision
        k, width, hidden, out_width, cb, hb, db = dims
        grad = grad.contiguous()
        num_experts = w_up.shape[0]
        routes = order.numel()
        need_dx = ctx.needs_input_grad[0]
        d_weights = weights.new_empty(routes)
        dx_routes = x.new_empty((routes, width)) if need_dx else x.new_empty(1)
        normed = x.new_empty((routes, hidden))
        dz = torch.empty_like(normed)
        tiles = triton.cdiv(routes, BLOCK_ROWS) + num_experts
        eb = triton.next_power_of_2(num_experts)
        _experts_backward_rows[(tiles,)](x, weights, order, offsets, w_up, b_up, gamma, w_down, routed, grad,
                                         d_weights, dx_routes, normed, dz, *dims, num_experts, eb,
                                         BLOCK_ROWS, ctx.eps, precision, need_dx, num_warps=WARPS)

        part_up = x.new_empty((SPLITS, num_experts, hb, cb))
        part_bias_up = x.new_empty((SPLITS, num_experts, hb))
        part_m = x.new_empty((SPLITS, num_experts, db, hb))
        part_bias_down = x.new_empty((SPLITS, num_experts, db))
        _experts_backward_params[(num_experts, SPLITS, 2)](
            x, weights, order, offsets, grad, normed, dz, part_up, part_bias_up, part_m, part_bias_down,
            *dims, num_experts, SPLITS, PARAM_ROWS, precision, num_warps=4,
        )
        d_up, d_down = torch.empty_like(w_up), torch.empty_like(w_down)
        d_bias_up, d_gamma, d_beta = (torch.empty_like(b_up) for _ in range(3))
        d_bias_down = x.new_empty((num_experts, out_width))
        part = min(32, hb)
        _experts_finalize[(num_experts, hb // part)](
            part_up, part_bias_up, part_m, part_bias_down, gamma, beta, w_down,
            d_up, d_bias_up, d_gamma, d_beta, d_down, d_bias_down,
            width, hidden, out_width, cb, hb, db, num_experts, SPLITS, part,
        )
        dx = _sum_by_token(dx_routes, None, x.shape[0], k, width) if need_dx else None
        return (dx, d_weights.view_as(weights), None, None, None,
                d_up, d_bias_up, d_gamma, d_beta, d_down, d_bias_down, None)


def routed_experts(x, choices, weights, experts):
    """Run each token through its k chosen experts and return the weighted sum."""
    if len(experts[0].network) != 4 or not isinstance(experts[0].network[2], torch.nn.LayerNorm):
        # The kernels compute exact GELU -> LayerNorm; moe.model.Expert is now Linear -> tanh GELU -> Linear.
        raise NotImplementedError(
            "The Triton expert kernel still implements the old Linear -> GELU -> LayerNorm -> Linear "
            "expert and does not match moe.model.Expert. Use the PyTorch experts instead "
            '("triton_experts": false in run.py configs, or the non-Triton backend in the notebook trainers).'
        )
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    k = choices.shape[-1]
    order, offsets = _pack(choices.contiguous(), len(experts))
    up, norm, down = zip(*((e.network[0], e.network[2], e.network[3]) for e in experts))

    def stack(layers, name):
        return torch.stack([getattr(layer, name) for layer in layers])

    out = _Experts.apply(flat, weights.reshape(-1).contiguous(), order, offsets, k,
                         stack(up, "weight"), stack(up, "bias"), stack(norm, "weight"),
                         stack(norm, "bias"), stack(down, "weight"), stack(down, "bias"), norm[0].eps)
    return out.view(*x.shape[:-1], out.shape[-1])


@triton.jit
def _router_forward(x, weight, bias, logits, top_w, top_i, tokens,
                    C: tl.constexpr, CB: tl.constexpr, E: tl.constexpr, EB: tl.constexpr,
                    k: tl.constexpr, KB: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c, e, j = tl.arange(0, CB), tl.arange(0, EB), tl.arange(0, KB)
    live, em = t < tokens, e < E
    xs = tl.load(x + t[:, None] * C + c[None, :], live[:, None] & (c[None, :] < C), 0.0)
    w = tl.load(weight + e[:, None] * C + c[None, :], em[:, None] & (c[None, :] < C), 0.0)
    scores = tl.dot(xs, tl.trans(w), input_precision="tf32x3") + tl.load(bias + e, em, 0.0)[None, :]
    tl.store(logits + t[:, None] * E + e[None, :], scores, live[:, None] & em[None, :])

    # Pick the k largest logits (descending, lowest index on ties), then softmax over them.
    scores = tl.where(em[None, :], scores, float("-inf"))
    chosen = tl.full((BT, KB), float("-inf"), tl.float32)
    ids = tl.zeros((BT, KB), tl.int32)
    for slot in tl.static_range(k):
        best = tl.max(scores, 1)
        idx = tl.min(tl.where(scores == best[:, None], e[None, :], EB), 1)
        chosen = tl.where(j[None, :] == slot, best[:, None], chosen)
        ids = tl.where(j[None, :] == slot, idx[:, None], ids)
        scores = tl.where(e[None, :] == idx[:, None], float("-inf"), scores)
    p = tl.exp(chosen - tl.max(chosen, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    out = live[:, None] & (j[None, :] < k)
    tl.store(top_w + t[:, None] * k + j[None, :], p, out)
    tl.store(top_i + t[:, None] * k + j[None, :], ids.to(tl.int64), out)


@triton.jit
def _router_backward(x, weight, top_w, top_i, d_logits, d_top_w, dx, part_w, part_b, tokens,
                     C: tl.constexpr, CB: tl.constexpr, E: tl.constexpr, EB: tl.constexpr,
                     k: tl.constexpr, KB: tl.constexpr, BT: tl.constexpr,
                     has_d_logits: tl.constexpr, need_dx: tl.constexpr):
    block = tl.program_id(0)
    t = block * BT + tl.arange(0, BT)
    c, e, j = tl.arange(0, CB), tl.arange(0, EB), tl.arange(0, KB)
    live, em, cm = t < tokens, e < E, c < C
    sel = live[:, None] & (j[None, :] < k)
    p = tl.load(top_w + t[:, None] * k + j[None, :], sel, 0.0)
    dp = tl.load(d_top_w + t[:, None] * k + j[None, :], sel, 0.0)
    ids = tl.load(top_i + t[:, None] * k + j[None, :], sel, 0).to(tl.int32)
    d_chosen = p * (dp - tl.sum(p * dp, 1)[:, None])
    if has_d_logits:
        g = tl.load(d_logits + t[:, None] * E + e[None, :], live[:, None] & em[None, :], 0.0)
    else:
        g = tl.zeros((BT, EB), tl.float32)
    for slot in tl.static_range(k):
        idx = tl.sum(tl.where(j[None, :] == slot, ids, 0), 1)
        value = tl.sum(tl.where(j[None, :] == slot, d_chosen, 0.0), 1)
        g += tl.where(e[None, :] == idx[:, None], value[:, None], 0.0)
    g = tl.where(live[:, None] & em[None, :], g, 0.0)
    xs = tl.load(x + t[:, None] * C + c[None, :], live[:, None] & cm[None, :], 0.0)
    if need_dx:
        w = tl.load(weight + e[:, None] * C + c[None, :], em[:, None] & cm[None, :], 0.0)
        tl.store(dx + t[:, None] * C + c[None, :], tl.dot(g, w, input_precision="tf32x3"),
                 live[:, None] & cm[None, :])
    tl.store(part_w + block * EB * CB + e[:, None] * CB + c[None, :],
             tl.dot(tl.trans(g), xs, input_precision="tf32x3"))
    tl.store(part_b + block * EB + e, tl.sum(g, 0))


_ROUTER_TOKENS = 64


class _Router(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, k):
        tokens, width = x.shape
        experts = weight.shape[0]
        dims = (width, triton.next_power_of_2(width), experts, max(16, triton.next_power_of_2(experts)),
                k, triton.next_power_of_2(k), _ROUTER_TOKENS)
        logits = x.new_empty((tokens, experts))
        top_w = x.new_empty((tokens, k))
        top_i = x.new_empty((tokens, k), dtype=torch.int64)
        _router_forward[(triton.cdiv(tokens, _ROUTER_TOKENS),)](x, weight, bias, logits, top_w, top_i,
                                                               tokens, *dims)
        ctx.save_for_backward(x, weight, top_w, top_i)
        ctx.dims = dims
        ctx.mark_non_differentiable(top_i)
        return logits, top_w, top_i

    @staticmethod
    def backward(ctx, d_logits, d_top_w, _):
        x, weight, top_w, top_i = ctx.saved_tensors
        width, cb, experts, eb, *_ = ctx.dims
        tokens = x.shape[0]
        blocks = triton.cdiv(tokens, _ROUTER_TOKENS)
        if d_top_w is None:
            d_top_w = torch.zeros_like(top_w)
        need_dx = ctx.needs_input_grad[0]
        dx = torch.empty_like(x) if need_dx else x.new_empty(1)
        part_w = x.new_empty((blocks, eb, cb))
        part_b = x.new_empty((blocks, eb))
        _router_backward[(blocks,)](x, weight, top_w, top_i,
                                    d_logits.contiguous() if d_logits is not None else x,
                                    d_top_w.contiguous(), dx, part_w, part_b, tokens, *ctx.dims,
                                    d_logits is not None, need_dx)
        d_weight = part_w.sum(0)[:experts, :width]
        d_bias = part_b.sum(0)[:experts]
        return dx if need_dx else None, d_weight, d_bias, None


def route(x, weight, bias, k):
    """Fused gate projection, top-k selection, and softmax over the selected logits.

    Returns (logits, top_weights, top_idx) with the same shapes as moe.Router.
    """
    shape = x.shape[:-1]
    logits, top_w, top_i = _Router.apply(x.reshape(-1, x.shape[-1]).contiguous(), weight, bias, k)
    return logits.view(*shape, -1), top_w.view(*shape, k), top_i.view(*shape, k)
