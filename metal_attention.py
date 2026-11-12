"""Metal forward and backward for unscaled, four-channel GPT-Neo attention."""

from functools import lru_cache

import mlx.core as mx

HEADER = r"""
template <ushort G>
float reduce_sum(float x) {
    for (ushort mask = G / 2; mask > 0; mask /= 2)
        x += simd_shuffle_xor(x, mask);
    return x;
}
template <ushort G>
float reduce_max(float x) {
    for (ushort mask = G / 2; mask > 0; mask /= 2)
        x = max(x, simd_shuffle_xor(x, mask));
    return x;
}
template <ushort G>
float4 reduce4(float4 x) {
    for (ushort mask = G / 2; mask > 0; mask /= 2)
        x += simd_shuffle_xor(x, mask);
    return x;
}
"""

FORWARD = r"""
    // Four SIMD lanes work on one query row. Each lane maintains a partial
    // softmax and weighted value sum, then all four merge their statistics.
    const uint tid = thread_position_in_grid.x;
    const uint row = tid / G;
    if (row >= ROWS) return;
    const uint lane = tid % G;
    const uint i = row % T;
    const uint base = row - i;
    const uint first = i + 1 > WINDOW ? i + 1 - WINDOW : 0;
    const float4 qr = reinterpret_cast<device const float4*>(q)[row];
    device const float4* keys = reinterpret_cast<device const float4*>(k) + base;
    device const float4* values = reinterpret_cast<device const float4*>(v) + base;
    float max_score = -INFINITY;
    float sum = 0.0f;
    float4 num = 0.0f;
    for (uint j = first + lane; j <= i; j += G) {
        float score = dot(qr, keys[j]);
        if (score > max_score) {
            const float rescale = fast::exp(max_score - score);
            num = fma(num, rescale, values[j]);
            sum = fma(sum, rescale, 1.0f);
            max_score = score;
        } else {
            const float p = fast::exp(score - max_score);
            num = fma(values[j], p, num);
            sum += p;
        }
    }
    const float max_row = reduce_max<G>(max_score);
    const float rescale = fast::exp(max_score - max_row);
    const float denom = reduce_sum<G>(sum * rescale);
    const float4 out = reduce4<G>(num * rescale) / denom;
    if (lane == 0) {
        reinterpret_cast<device float4*>(y)[row] = out;
        lse[row] = max_row + log(denom);
    }
"""

DQ = r"""
    // dS_ij = P_ij * (dY_i dot V_j - dY_i dot Y_i).
    const uint tid = thread_position_in_grid.x;
    const uint row = tid / G;
    if (row >= ROWS) return;
    const uint lane = tid % G;
    const uint i = row % T;
    const uint base = row - i;
    const uint first = i + 1 > WINDOW ? i + 1 - WINDOW : 0;
    const float4 qr = reinterpret_cast<device const float4*>(q)[row];
    const float4 dyr = reinterpret_cast<device const float4*>(dy)[row];
    const float4 yr = reinterpret_cast<device const float4*>(y)[row];
    const float d = dot(dyr, yr);
    const float norm = lse[row];
    device const float4* keys = reinterpret_cast<device const float4*>(k) + base;
    device const float4* values = reinterpret_cast<device const float4*>(v) + base;
    float4 acc = 0.0f;
    for (uint j = first + lane; j <= i; j += G) {
        const float4 kj = keys[j];
        const float p = fast::exp(dot(qr, kj) - norm);
        const float ds = p * (dot(dyr, values[j]) - d);
        acc = fma(kj, ds, acc);
    }
    acc = reduce4<G>(acc);
    if (lane == 0) {
        reinterpret_cast<device float4*>(dq)[row] = acc;
        delta[row] = d;
    }
"""

DKV = r"""
    // Each lane group owns a key row, so dK and dV need no atomic updates.
    const uint tid = thread_position_in_grid.x;
    const uint row = tid / G;
    if (row >= ROWS) return;
    const uint lane = tid % G;
    const uint j = row % T;
    const uint base = row - j;
    const uint end = min(uint(T), j + WINDOW);
    const float4 kr = reinterpret_cast<device const float4*>(k)[row];
    const float4 vr = reinterpret_cast<device const float4*>(v)[row];
    device const float4* queries = reinterpret_cast<device const float4*>(q) + base;
    device const float4* grads = reinterpret_cast<device const float4*>(dy) + base;
    float4 acc_k = 0.0f;
    float4 acc_v = 0.0f;
    for (uint i = j + lane; i < end; i += G) {
        const float4 qi = queries[i];
        const float4 gi = grads[i];
        const float p = fast::exp(dot(qi, kr) - lse[base + i]);
        const float ds = p * (dot(gi, vr) - delta[base + i]);
        acc_k = fma(qi, ds, acc_k);
        acc_v = fma(gi, p, acc_v);
    }
    acc_k = reduce4<G>(acc_k);
    acc_v = reduce4<G>(acc_v);
    if (lane == 0) {
        reinterpret_cast<device float4*>(dk)[row] = acc_k;
        reinterpret_cast<device float4*>(dv)[row] = acc_v;
    }
"""

def _kernel(name, inputs, outputs, source):
    return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs,
                                source=source, header=HEADER)

_forward = _kernel("tiny_attention_fwd", ["q", "k", "v"], ["y", "lse"], FORWARD)
_backward_q = _kernel("tiny_attention_dq", ["q", "k", "v", "dy", "y", "lse"], ["dq", "delta"], DQ)
_backward_kv = _kernel("tiny_attention_dkv", ["q", "k", "v", "dy", "lse", "delta"], ["dk", "dv"], DKV)


def _launch(op, inputs, outputs, shape, window):
    group = 4
    rows = shape[0] * shape[1] * shape[2]
    return op(inputs=inputs, output_shapes=outputs, output_dtypes=[mx.float32] * len(outputs),
              template=[("T", shape[2]), ("WINDOW", window), ("ROWS", rows), ("G", group)],
              grid=(rows * group, 1, 1), threadgroup=(128, 1, 1))


@lru_cache(maxsize=16)
def _attention(window):
    @mx.custom_function
    def run(q, k, v):
        shape = q.shape
        return tuple(_launch(_forward, [q, k, v], [shape, shape[:-1]], shape, window))

    @run.vjp
    def vjp(primals, cotangents, outputs):
        q, k, v = primals
        dy, _ = cotangents
        y, lse = outputs
        shape = q.shape
        dq, delta = _launch(_backward_q, [q, k, v, dy, y, lse], [shape, shape[:-1]], shape, window)
        dk, dv = _launch(_backward_kv, [q, k, v, dy, lse, delta], [shape, shape], shape, window)
        return dq, dk, dv

    return run


def causal_attention(q, k, v, window):
    """Return the attention output for FP32 arrays shaped (batch, heads, time, 4)."""
    return _attention(window)(q, k, v)[0]
