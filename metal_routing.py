"""Stable four-expert top-2 dispatch and differentiable feature transfers."""

import mlx.core as mx

_TOP2 = r"""
    uint token = thread_position_in_grid.x;
    uint local = thread_position_in_threadgroup.x;
    uint tile = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    bool valid = token < N;
    uint first = 4;
    uint second = 4;
    if (valid) {
        device const float* scores = logits + 4 * token;
        first = scores[1] > scores[0] ? 1 : 0;
        second = 1 - first;
        for (uint e = 2; e < 4; ++e) {
            if (scores[e] > scores[first]) {
                second = first;
                first = e;
            } else if (scores[e] > scores[second]) {
                second = e;
            }
        }
    }

    // Assignments retain their token order within each expert.
    threadgroup uint counts[8][4];
    uint rank_first = 0;
    uint rank_second = 0;
    for (uint e = 0; e < 4; ++e) {
        uint chosen = uint(first == e || second == e);
        uint rank = simd_prefix_exclusive_sum(chosen);
        uint count = simd_sum(chosen);
        if (lane == 0) counts[simd][e] = count;
        if (first == e) rank_first = rank;
        if (second == e) rank_second = rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local < 4) {
        uint count = 0;
        for (uint g = 0; g < 8; ++g) count += counts[g][local];
        histogram[tile * 4 + local] = count;
    }
    if (valid) {
        for (uint g = 0; g < simd; ++g) {
            rank_first += counts[g][first];
            rank_second += counts[g][second];
        }
        selected[2 * token] = first;
        selected[2 * token + 1] = second;
        ranks[2 * token] = rank_first;
        ranks[2 * token + 1] = rank_second;
    }
"""

_DISPATCH = r"""
    // Combine per-tile counts into expert offsets and build both permutations.
    uint token = thread_position_in_grid.x;
    uint local = thread_position_in_threadgroup.x;
    uint tile = threadgroup_position_in_grid.x;
    threadgroup uint totals[4];
    threadgroup uint previous[4];
    if (local < 4) {
        uint total = 0;
        uint prefix = 0;
        for (uint t = 0; t < TILES; ++t) {
            uint count = histogram[t * 4 + local];
            total += count;
            if (t < tile) prefix += count;
        }
        totals[local] = total;
        previous[local] = prefix;
        if (tile == 0) counts[local] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (token >= N) return;

    for (uint slot = 0; slot < 2; ++slot) {
        uint assignment = token * 2 + slot;
        uint expert = selected[assignment];
        uint destination = previous[expert] + ranks[assignment];
        for (uint e = 0; e < expert; ++e) destination += totals[e];
        order[destination] = assignment;
        experts[destination] = expert;
        inverse[assignment] = destination;
    }
"""

_top2 = mx.fast.metal_kernel(
    name="expert_top2", input_names=["logits"], output_names=["selected", "ranks", "histogram"],
    source=_TOP2,
)
_dispatch = mx.fast.metal_kernel(
    name="expert_dispatch", input_names=["selected", "ranks", "histogram"],
    output_names=["order", "experts", "inverse", "counts"], source=_DISPATCH,
)

def route_top2(logits):
    """Return selected experts, both permutations, sorted IDs, and counts."""
    n = logits.shape[0]
    tiles = (n + 255) // 256
    selected, ranks, histogram = _top2(
        inputs=[mx.stop_gradient(logits)], output_shapes=[(n, 2), (n, 2), (tiles, 4)],
        output_dtypes=[mx.uint32] * 3, grid=(tiles * 256, 1, 1), threadgroup=(256, 1, 1),
        template=[("N", n)],
    )
    order, experts, inverse, counts = _dispatch(
        inputs=[selected, ranks, histogram], output_shapes=[(2 * n,)] * 3 + [(4,)],
        output_dtypes=[mx.uint32] * 4, grid=(tiles * 256, 1, 1), threadgroup=(256, 1, 1),
        template=[("N", n), ("TILES", tiles)],
    )
    return selected, order, experts, inverse, counts

_dispatch_features = mx.fast.metal_kernel(
    name="dispatch_expert_features", input_names=["x", "order"], output_names=["routed"],
    source=r"""
    uint idx = thread_position_in_grid.x;
    if (idx >= N * 2 * WIDTH) return;
    uint token = order[idx / WIDTH] / 2;
    routed[idx] = x[token * WIDTH + idx % WIDTH];
    """,
)

_dispatch_features_grad = mx.fast.metal_kernel(
    name="dispatch_expert_features_grad", input_names=["dy", "inverse"], output_names=["dx"],
    source=r"""
    uint idx = thread_position_in_grid.x;
    if (idx >= N * WIDTH) return;
    uint token = idx / WIDTH;
    uint feature = idx % WIDTH;
    dx[idx] = dy[inverse[2 * token] * WIDTH + feature] +
              dy[inverse[2 * token + 1] * WIDTH + feature];
    """,
)

@mx.custom_function
def dispatch_features(x, order, inverse):
    n, width = x.shape
    routed, = _dispatch_features(
        inputs=[x, order], output_shapes=[(2 * n, width)], output_dtypes=[x.dtype],
        grid=(2 * n * width, 1, 1), threadgroup=(256, 1, 1),
        template=[("N", n), ("WIDTH", width)],
    )
    return routed

@dispatch_features.vjp
def _dispatch_vjp(primals, dy, output):
    # Every token has exactly two routes, so the gradient needs no atomics.
    x, order, inverse = primals
    n, width = x.shape
    dx, = _dispatch_features_grad(
        inputs=[dy, inverse], output_shapes=[x.shape], output_dtypes=[x.dtype],
        grid=(n * width, 1, 1), threadgroup=(256, 1, 1),
        template=[("N", n), ("WIDTH", width)],
    )
    return dx, mx.zeros_like(order), mx.zeros_like(inverse)


_combine = mx.fast.metal_kernel(
    name="combine_expert_features", input_names=["y", "bias", "experts", "weights", "inverse"],
    output_names=["out"], source=r"""
    // out = sum over the token's two routes of w * (y_route + b_expert).
    uint idx = thread_position_in_grid.x;
    if (idx >= N * 64) return;
    uint token = idx / 64;
    uint feature = idx % 64;
    uint p = 2 * token;
    uint r0 = inverse[p];
    uint r1 = inverse[p + 1];
    out[idx] = (y[r0 * 64 + feature] + bias[experts[r0] * 64 + feature]) * weights[p] +
               (y[r1 * 64 + feature] + bias[experts[r1] * 64 + feature]) * weights[p + 1];
    """,
)

_combine_grad = mx.fast.metal_kernel(
    name="combine_expert_features_grad", input_names=["y", "bias", "experts", "weights", "inverse", "dy"],
    output_names=["dy_expert", "dweights"],
    source=r"""
    uint tid = thread_position_in_grid.x;
    uint token = tid / 32;
    if (token >= N) return;
    uint lane = tid % 32;
    uint offset = token * 64 + lane;
    float d0 = dy[offset];
    float d1 = dy[offset + 32];
    for (uint slot = 0; slot < 2; ++slot) {
        uint route = token * 2 + slot;
        uint row = inverse[route];
        uint expert_offset = row * 64 + lane;
        uint bias_offset = experts[row] * 64 + lane;
        float dweight = simd_sum(d0 * (y[expert_offset] + bias[bias_offset]) +
                                 d1 * (y[expert_offset + 32] + bias[bias_offset + 32]));
        dy_expert[expert_offset] = d0 * weights[route];
        dy_expert[expert_offset + 32] = d1 * weights[route];
        if (lane == 0) dweights[route] = dweight;
    }
    """,
)

_segment_sum = mx.fast.metal_kernel(
    name="expert_segment_sum", input_names=["values", "experts"], output_names=["out"],
    atomic_outputs=True, source=r"""
    // Rows arrive sorted by expert. Each SIMD group sums R consecutive rows in
    // registers and adds to an expert's row only when the expert changes.
    uint tid = thread_position_in_grid.x;
    uint start = (tid / 32) * R;
    if (start >= ROWS) return;
    uint lane = tid % 32;
    uint end = min(start + R, uint(ROWS));
    uint current = experts[start];
    float a = 0.0f;
    float b = 0.0f;
    for (uint row = start; row <= end; ++row) {
        uint ex = row < end ? uint(experts[row]) : 0xffffffffu;
        if (ex != current) {
            atomic_fetch_add_explicit(&out[current * 64 + lane], a, memory_order_relaxed);
            atomic_fetch_add_explicit(&out[current * 64 + lane + 32], b, memory_order_relaxed);
            a = b = 0.0f;
            current = ex;
        }
        if (row == end) break;
        a += values[row * 64 + lane];
        b += values[row * 64 + lane + 32];
    }
    """,
)


@mx.custom_function
def combine(y, bias, experts, weights, inverse):
    """Weighted sum of each token's two expert rows plus each expert's output bias.

    ``y`` holds the expert-sorted rows, ``experts`` their expert IDs, and
    ``bias`` is shaped (experts, 64).
    """
    n = weights.shape[0]
    out, = _combine(
        inputs=[y, bias, experts, weights, inverse], output_shapes=[(n, 64)], output_dtypes=[y.dtype],
        grid=(n * 64, 1, 1), threadgroup=(256, 1, 1), template=[("N", n)],
    )
    return out

@combine.vjp
def _combine_vjp(primals, dy, output):
    y, bias, experts, weights, inverse = primals
    n = weights.shape[0]
    dy_expert, dweights = _combine_grad(
        inputs=[y, bias, experts, weights, inverse, dy], output_shapes=[y.shape, weights.shape],
        output_dtypes=[y.dtype, weights.dtype], grid=(n * 32, 1, 1),
        threadgroup=(256, 1, 1), template=[("N", n)],
    )
    rows, group = y.shape[0], 16
    dbias, = _segment_sum(
        inputs=[dy_expert, experts], output_shapes=[bias.shape], output_dtypes=[bias.dtype],
        grid=((rows + group - 1) // group * 32, 1, 1), threadgroup=(256, 1, 1),
        template=[("ROWS", rows), ("R", group)], init_value=0,
    )
    return dy_expert, dbias, mx.zeros_like(experts), dweights, mx.zeros_like(inverse)
