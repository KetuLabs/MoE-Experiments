"""Fused FP32 expert bias, GELU and LayerNorm with a Metal backward pass."""

import mlx.core as mx

_HEADER = r"""
float gaussian_cdf(float x) {
    // Standard five-term approximation to erf.
    float a = abs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float p = (((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t - 0.284496736f)*t + 0.254829592f;
    float e = p * t * fast::exp(-a*a);
    return x < 0.0f ? 0.5f * e : 1.0f - 0.5f * e;
}
"""

_fwd = mx.fast.metal_kernel(
    name="expert_gelu_norm", input_names=["x", "bias", "gamma", "beta", "expert"],
    output_names=["y", "normed", "scale"], header=_HEADER, source=r"""
    uint tid = thread_position_in_grid.x;
    uint row = tid / 32;
    if (row >= N) return;
    uint lane = tid % 32;
    uint e = expert[row] * 128;
    float z[4];
    float sum = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        uint col = lane + 32*i;
        float a = x[row*128 + col] + bias[e+col];
        z[i] = a * gaussian_cdf(a);
        sum += z[i];
    }
    float mean = simd_sum(sum) / 128.0f;
    float variance = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        z[i] -= mean;
        variance += z[i] * z[i];
    }
    float inv = rsqrt(simd_sum(variance) / 128.0f + 1.0e-5f);
    if (lane == 0) scale[row] = inv;
    for (uint i = 0; i < 4; ++i) {
        uint col = lane + 32*i;
        float n = z[i] * inv;
        normed[row*128 + col] = n;
        y[row*128 + col] = n * gamma[e+col] + beta[e+col];
    }
    """,
)

_bwd = mx.fast.metal_kernel(
    name="expert_gelu_norm_grad", input_names=["x", "bias", "gamma", "expert", "normed", "scale", "dy"],
    output_names=["dx", "dbias", "dgamma", "dbeta"], header=_HEADER, atomic_outputs=True, source=r"""
    // Each SIMD group walks R consecutive rows. Rows arrive sorted by expert,
    // so it sums the parameter gradients in registers and adds them to the
    // expert's row only when the expert changes.
    uint tid = thread_position_in_grid.x;
    uint start = (tid / 32) * R;
    if (start >= N) return;
    uint lane = tid % 32;
    uint end = min(start + R, uint(N));
    uint current = expert[start];
    float sum_dx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_dyn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_dy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint row = start; row <= end; ++row) {
        uint ex = row < end ? uint(expert[row]) : 0xffffffffu;
        if (ex != current) {
            for (uint i = 0; i < 4; ++i) {
                uint at = current * 128 + lane + 32*i;
                atomic_fetch_add_explicit(&dbias[at], sum_dx[i], memory_order_relaxed);
                atomic_fetch_add_explicit(&dgamma[at], sum_dyn[i], memory_order_relaxed);
                atomic_fetch_add_explicit(&dbeta[at], sum_dy[i], memory_order_relaxed);
                sum_dx[i] = sum_dyn[i] = sum_dy[i] = 0.0f;
            }
            current = ex;
        }
        if (row == end) break;
        uint e = ex * 128;
        float d[4];
        float g[4];
        float n[4];
        float sum_g = 0.0f;
        float sum_gn = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            uint col = lane + 32*i;
            d[i] = dy[row*128+col];
            g[i] = d[i] * gamma[e+col];
            n[i] = normed[row*128+col];
            sum_g += g[i];
            sum_gn += g[i] * n[i];
        }
        float mean_g = simd_sum(sum_g) / 128.0f;
        float mean_gn = simd_sum(sum_gn) / 128.0f;
        for (uint i = 0; i < 4; ++i) {
            uint col = lane + 32*i;
            float a = x[row*128+col] + bias[e+col];
            float gelu_grad = gaussian_cdf(a) + a * 0.3989422804014327f * fast::exp(-0.5f*a*a);
            float value = (g[i] - mean_g - n[i] * mean_gn) * scale[row] * gelu_grad;
            atomic_store_explicit(&dx[row*128+col], value, memory_order_relaxed);
            sum_dx[i] += value;
            sum_dyn[i] += d[i] * n[i];
            sum_dy[i] += d[i];
        }
    }
    """,
)

_ROWS_PER_GROUP = 16

@mx.custom_function
def _activation(x, bias, gamma, beta, expert):
    n = x.shape[0]
    return tuple(_fwd(
        inputs=[x, bias, gamma, beta, expert], output_shapes=[x.shape, x.shape, (n,)],
        output_dtypes=[mx.float32] * 3, grid=(n*32, 1, 1), threadgroup=(256, 1, 1),
        template=[("N", n)],
    ))

@_activation.vjp
def _activation_vjp(primals, cotangents, outputs):
    x, bias, gamma, beta, expert = primals
    dy, _, _ = cotangents
    _, normed, scale = outputs
    n = x.shape[0]
    groups = (n + _ROWS_PER_GROUP - 1) // _ROWS_PER_GROUP
    dx, dbias, dgamma, dbeta = _bwd(
        inputs=[x, bias, gamma, expert, normed, scale, dy],
        output_shapes=[x.shape, bias.shape, gamma.shape, beta.shape],
        output_dtypes=[mx.float32] * 4, grid=(groups * 32, 1, 1), threadgroup=(256, 1, 1),
        template=[("N", n), ("R", _ROWS_PER_GROUP)], init_value=0,
    )
    return dx, dbias, dgamma, dbeta, mx.zeros_like(expert)


def fused_activation(x, bias, gamma, beta, expert):
    """Normalize each routed 128-wide row with its expert's affine parameters."""
    return _activation(x, bias, gamma, beta, mx.stop_gradient(expert))[0]
