"""Metal forward and backward for unscaled, four-channel GPT-Neo attention.

Inputs use the projection layout (batch, time, heads, 4), so the model needs
no transposes. One threadgroup handles one (batch, head) pair and keeps that
head's keys and values (or queries and output gradients) in threadgroup
memory. Each thread owns row r and row T - 1 - r, so every thread does about
the same causal work.
"""

from functools import lru_cache

import mlx.core as mx

HEADER = r"""
// Element (b, t, h) of a (B, T, H, 4) array, viewed as float4. A macro, so
// it expands where the kernel's T and H template parameters are in scope.
#define AT(b, t, h) (((b) * T + (t)) * H + (h))
"""

FORWARD = r"""
    // Two passes per query row: find the row maximum, then accumulate the
    // softmax sum and weighted values with one exp per key.
    const uint tid = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.y / H;
    const uint h = threadgroup_position_in_grid.y % H;
    threadgroup float4 keys[T];
    threadgroup float4 values[T];
    device const float4* q4 = reinterpret_cast<device const float4*>(q);
    device const float4* k4 = reinterpret_cast<device const float4*>(k);
    device const float4* v4 = reinterpret_cast<device const float4*>(v);
    for (uint t = tid; t < T; t += THREADS) {
        keys[t] = k4[AT(b, t, h)];
        values[t] = v4[AT(b, t, h)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 2; ++pass) {
        if (tid >= (pass == 0 ? (T + 1) / 2 : T / 2)) break;
        const uint i = pass == 0 ? tid : T - 1 - tid;
        const uint first = i + 1 > WINDOW ? i + 1 - WINDOW : 0;
        const float4 qi = q4[AT(b, i, h)];
        float peak = -INFINITY;
        for (uint j = first; j <= i; ++j) peak = max(peak, dot(qi, keys[j]));
        float sum = 0.0f;
        float4 acc = 0.0f;
        for (uint j = first; j <= i; ++j) {
            const float p = fast::exp(dot(qi, keys[j]) - peak);
            sum += p;
            acc = fma(values[j], p, acc);
        }
        reinterpret_cast<device float4*>(y)[AT(b, i, h)] = acc / sum;
        lse[AT(b, i, h)] = peak + log(sum);
    }
"""

DQ = r"""
    // dS_ij = P_ij * (dY_i dot V_j - dY_i dot Y_i), and dQ_i = sum_j dS_ij K_j.
    const uint tid = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.y / H;
    const uint h = threadgroup_position_in_grid.y % H;
    threadgroup float4 keys[T];
    threadgroup float4 values[T];
    device const float4* k4 = reinterpret_cast<device const float4*>(k);
    device const float4* v4 = reinterpret_cast<device const float4*>(v);
    for (uint t = tid; t < T; t += THREADS) {
        keys[t] = k4[AT(b, t, h)];
        values[t] = v4[AT(b, t, h)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 2; ++pass) {
        if (tid >= (pass == 0 ? (T + 1) / 2 : T / 2)) break;
        const uint i = pass == 0 ? tid : T - 1 - tid;
        const uint row = AT(b, i, h);
        const uint first = i + 1 > WINDOW ? i + 1 - WINDOW : 0;
        const float4 qi = reinterpret_cast<device const float4*>(q)[row];
        const float4 dyi = reinterpret_cast<device const float4*>(dy)[row];
        const float d = dot(dyi, reinterpret_cast<device const float4*>(y)[row]);
        const float norm = lse[row];
        float4 acc = 0.0f;
        for (uint j = first; j <= i; ++j) {
            const float4 kj = keys[j];
            const float p = fast::exp(dot(qi, kj) - norm);
            acc = fma(kj, p * (dot(dyi, values[j]) - d), acc);
        }
        reinterpret_cast<device float4*>(dq)[row] = acc;
        delta[row] = d;
    }
"""

DKV = r"""
    // Each thread owns key rows, so dK and dV need no atomic updates.
    const uint tid = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.y / H;
    const uint h = threadgroup_position_in_grid.y % H;
    threadgroup float4 queries[T];
    threadgroup float4 grads[T];
    threadgroup float norms[T];
    threadgroup float deltas[T];
    device const float4* q4 = reinterpret_cast<device const float4*>(q);
    device const float4* dy4 = reinterpret_cast<device const float4*>(dy);
    for (uint t = tid; t < T; t += THREADS) {
        const uint row = AT(b, t, h);
        queries[t] = q4[row];
        grads[t] = dy4[row];
        norms[t] = lse[row];
        deltas[t] = delta[row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 2; ++pass) {
        if (tid >= (pass == 0 ? (T + 1) / 2 : T / 2)) break;
        const uint j = pass == 0 ? tid : T - 1 - tid;
        const uint row = AT(b, j, h);
        const uint end = min(uint(T), j + WINDOW);
        const float4 kj = reinterpret_cast<device const float4*>(k)[row];
        const float4 vj = reinterpret_cast<device const float4*>(v)[row];
        float4 acc_k = 0.0f;
        float4 acc_v = 0.0f;
        for (uint i = j; i < end; ++i) {
            const float4 qi = queries[i];
            const float4 gi = grads[i];
            const float p = fast::exp(dot(qi, kj) - norms[i]);
            acc_k = fma(qi, p * (dot(gi, vj) - deltas[i]), acc_k);
            acc_v = fma(gi, p, acc_v);
        }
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
    batch, length, heads, _ = shape
    threads = max(32, ((length + 1) // 2 + 31) // 32 * 32)
    return op(inputs=inputs, output_shapes=outputs, output_dtypes=[mx.float32] * len(outputs),
              template=[("T", length), ("H", heads), ("WINDOW", window), ("THREADS", threads)],
              grid=(threads, batch * heads, 1), threadgroup=(threads, 1, 1))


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
    """Return attention for contiguous FP32 arrays shaped (batch, time, heads, 4).

    Supports up to 512 positions, the limit of the threadgroup buffers.
    """
    if q.shape[1] > 512:
        raise ValueError("Metal attention supports at most 512 positions.")
    return _attention(window)(q, k, v)[0]
