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
    name="expert_gelu_norm_input_grad", input_names=["x", "bias", "gamma", "expert", "normed", "scale", "dy"],
    output_names=["dx"], header=_HEADER, source=r"""
    uint tid = thread_position_in_grid.x;
    uint row = tid / 32;
    if (row >= N) return;
    uint lane = tid % 32;
    uint e = expert[row] * 128;
    float g[4];
    float n[4];
    float sum_g = 0.0f;
    float sum_gn = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        uint col = lane + 32*i;
        g[i] = dy[row*128+col] * gamma[e+col];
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
        dx[row*128+col] = (g[i] - mean_g - n[i] * mean_gn) * scale[row] * gelu_grad;
    }
    """,
)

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
    dx, = _bwd(
        inputs=[x, bias, gamma, expert, normed, scale, dy], output_shapes=[x.shape],
        output_dtypes=[mx.float32], grid=(n*32, 1, 1), threadgroup=(256, 1, 1),
        template=[("N", n)],
    )
    return (dx, mx.zeros_like(bias).at[expert].add(dx),
            mx.zeros_like(gamma).at[expert].add(dy * normed),
            mx.zeros_like(beta).at[expert].add(dy), mx.zeros_like(expert))


def fused_activation(x, bias, gamma, beta, expert):
    """Normalize each routed 128-wide row with its expert's affine parameters."""
    return _activation(x, bias, gamma, beta, mx.stop_gradient(expert))[0]
