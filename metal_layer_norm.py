"""FP32 LayerNorm whose backward does not compute unused affine gradients.

MLX's fused LayerNorm backward always produces the weight and bias gradients
too: column reductions over every row. In this model every LayerNorm is
frozen, so that work is wasted. Here one SIMD group normalizes each row, the
backward kernel computes only the input gradient, and the weight and bias
gradients are ordinary lazy MLX ops that never run when nothing uses them.
"""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

_FORWARD = r"""
    // One SIMD group per row; each lane holds WIDTH / 32 columns.
    constexpr uint K = WIDTH / 32;
    const uint row = thread_position_in_grid.x / 32;
    if (row >= ROWS) return;
    const uint lane = thread_index_in_simdgroup;
    float v[K];
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) {
        v[k] = x[row * WIDTH + lane + 32 * k];
        sum += v[k];
    }
    const float mean = simd_sum(sum) / WIDTH;
    float var = 0.0f;
    for (uint k = 0; k < K; ++k) {
        v[k] -= mean;
        var += v[k] * v[k];
    }
    const float rstd = rsqrt(simd_sum(var) / WIDTH + EPS);
    for (uint k = 0; k < K; ++k) {
        const uint col = lane + 32 * k;
        y[row * WIDTH + col] = v[k] * rstd * weight[col] + bias[col];
    }
    if (lane == 0) {
        means[row] = mean;
        rstds[row] = rstd;
    }
"""

_BACKWARD = r"""
    // dx = rstd * (g - mean(g) - xhat * mean(g * xhat)), with g = dy * weight.
    constexpr uint K = WIDTH / 32;
    const uint row = thread_position_in_grid.x / 32;
    if (row >= ROWS) return;
    const uint lane = thread_index_in_simdgroup;
    const float mean = means[row];
    const float rstd = rstds[row];
    float g[K];
    float xhat[K];
    float sum_g = 0.0f;
    float sum_gx = 0.0f;
    for (uint k = 0; k < K; ++k) {
        const uint col = lane + 32 * k;
        xhat[k] = (x[row * WIDTH + col] - mean) * rstd;
        g[k] = dy[row * WIDTH + col] * weight[col];
        sum_g += g[k];
        sum_gx += g[k] * xhat[k];
    }
    const float mean_g = simd_sum(sum_g) / WIDTH;
    const float mean_gx = simd_sum(sum_gx) / WIDTH;
    for (uint k = 0; k < K; ++k) {
        dx[row * WIDTH + lane + 32 * k] = rstd * (g[k] - mean_g - xhat[k] * mean_gx);
    }
"""

def _launch(op, inputs, shapes, rows, width):
    return op(inputs=inputs, output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes),
              grid=(rows * 32, 1, 1), threadgroup=(256, 1, 1),
              template=[("ROWS", rows), ("WIDTH", width)])


@lru_cache(maxsize=None)
def _layer_norm(eps):
    # Kernel templates take only integers and types, so eps goes into the source.
    tag = f"{eps:.3e}".replace(".", "p").replace("-", "m").replace("+", "")
    _fwd = mx.fast.metal_kernel(name=f"layer_norm_rows_{tag}", input_names=["x", "weight", "bias"],
                                output_names=["y", "means", "rstds"],
                                source=_FORWARD.replace("EPS", f"{float(eps)!r}f"))
    _bwd = mx.fast.metal_kernel(name="layer_norm_rows_dx", input_names=["x", "weight", "means", "rstds", "dy"],
                                output_names=["dx"], source=_BACKWARD)

    @mx.custom_function
    def run(x, weight, bias):
        rows, width = x.shape
        return tuple(_launch(_fwd, [x, weight, bias], [x.shape, (rows,), (rows,)], rows, width))

    @run.vjp
    def vjp(primals, cotangents, outputs):
        x, weight, _ = primals
        dy = cotangents[0]
        _, means, rstds = outputs
        rows, width = x.shape
        dx, = _launch(_bwd, [x, weight, means, rstds, dy], [x.shape], rows, width)
        # Lazy: evaluated only when a trainable LayerNorm needs them.
        xhat = (x - means[:, None]) * rstds[:, None]
        return dx, (dy * xhat).sum(axis=0), dy.sum(axis=0)

    return run


class LayerNorm(nn.LayerNorm):
    """Drop-in ``nn.LayerNorm`` that uses the Metal kernels for FP32 rows whose
    width is a multiple of 32, and stock MLX otherwise."""

    def __call__(self, x):
        width = x.shape[-1]
        if (x.dtype != mx.float32 or width % 32 or width > 1024 or "weight" not in self
                or "bias" not in self or not mx.metal.is_available()):
            return super().__call__(x)
        rows = x.size // width
        y = _layer_norm(self.eps)(x.reshape(rows, width), self.weight, self.bias)[0]
        return y.reshape(x.shape)
