"""Full-vocabulary cross-entropy for a frozen 64-wide BF16 language-model head."""

import platform
from functools import lru_cache

import mlx.core as mx

_HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <typename Type>
using Matrix = tensor<Type, dextents<int, 2>, tensor_inline>;

template <int M, int C>
void project_logits(device const bfloat* x, device const bfloat* w,
                    threadgroup float* buf) {
    auto a = Matrix<device bfloat>(const_cast<device bfloat*>(x), dextents<int, 2>(64, M));
    auto b = Matrix<device bfloat>(const_cast<device bfloat*>(w), dextents<int, 2>(64, C));
    auto c = Matrix<threadgroup float>(buf, dextents<int, 2>(C, M));
    constexpr auto desc = matmul2d_descriptor(M, C, 64, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_tile = a.slice(0, 0);
    auto b_tile = b.slice(0, 0);
    auto c_tile = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a_tile)>,
        metal::remove_addrspace_t<decltype(b_tile)>, float>();
    op.run(a_tile, b_tile, c_tile);
    c_tile.store(c);
}

template <typename T>
T row_sum(T x) {
    x += simd_shuffle_xor(x, 1);
    x += simd_shuffle_xor(x, 2);
    x += simd_shuffle_xor(x, 4);
    return x;
}
float row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    x = max(x, simd_shuffle_xor(x, 2));
    return max(x, simd_shuffle_xor(x, 4));
}
"""

_FORWARD = r"""
    // One threadgroup owns 16 tokens and a contiguous vocabulary chunk.
    // Keep only each token's log-normalizer and target logit for that chunk.
    constexpr int M = 16;
    uint lane = thread_position_in_threadgroup.x;
    uint row_tile = threadgroup_position_in_grid.x;
    uint col_tile = threadgroup_position_in_grid.y;
    uint row = row_tile * M + lane / 8;
    uint sublane = lane % 8;
    uint label = row < ROWS ? targets[row] : 0;
    threadgroup float buf[M * C];
    float m = -INFINITY;
    float s = 0.0f;
    float value = 0.0f;

    for (uint tile = 0; tile < CHUNK / C; ++tile) {
        uint offset = col_tile * CHUNK + tile * C;
        project_logits<M, C>(x + row_tile * M * 64, weight + offset * 64, buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* row_data = buf + (lane / 8) * C;
        float max_logit = -INFINITY;
        for (uint col = sublane; col < C; col += 8) {
            if (offset + col < VOCAB) max_logit = max(max_logit, float(bfloat(row_data[col])));
        }
        max_logit = row_max(max_logit);
        if (offset < VOCAB) {
            float next = max(m, max_logit);
            s *= fast::exp(m - next);
            for (uint col = sublane; col < C; col += 8) {
                if (offset + col < VOCAB) s += fast::exp(float(bfloat(row_data[col])) - next);
            }
            m = next;
            if (sublane == 0 && label >= offset && label < offset + C) {
                value = float(bfloat(row_data[label - offset]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s = row_sum(s);
    if (sublane == 0 && row < ROWS) {
        partial[col_tile * ROWS + row] = m + log(s);
        chosen[col_tile * ROWS + row] = value;
    }
"""

_BWD = r"""
    // Recompute each logits tile in threadgroup memory, then immediately
    // contract its softmax gradient with the corresponding head weights.
    constexpr int M = 16;
    uint lane = thread_position_in_threadgroup.x;
    uint row_tile = threadgroup_position_in_grid.x;
    uint col_tile = threadgroup_position_in_grid.y;
    threadgroup float buf[M * C];
    threadgroup float grad_tile[M * 64];
    threadgroup bfloat grad_logits[M * C];

    auto a = Matrix<threadgroup bfloat>(grad_logits, dextents<int, 2>(C, M));
    auto b = Matrix<device bfloat>(const_cast<device bfloat*>(weight) + col_tile * CHUNK * 64, dextents<int, 2>(64, CHUNK));
    auto a_slice = a.slice(0, 0);
    auto b_slice = b.slice(0, 0);
    constexpr auto desc = matmul2d_descriptor(M, 64, C, false, false, true,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a_slice)>,
        metal::remove_addrspace_t<decltype(b_slice)>, float>();
    for (auto it = acc.begin(); it != acc.end(); ++it) *it = 0.0f;

    for (uint tile = 0; tile < CHUNK / C; ++tile) {
        uint offset = col_tile * CHUNK + tile * C;
        if (offset >= VOCAB) break;
        project_logits<M, C>(x + row_tile * M * 64, weight + offset * 64, buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < M * C; i += 128) {
            uint row = row_tile * M + i / C;
            uint col = offset + i % C;
            float g = 0.0f;
            if (row < ROWS && col < VOCAB) {
                float p = fast::exp(float(bfloat(buf[i])) - lse[row]);
                g = dy[row] * (p - float(col == uint(targets[row])));
            }
            grad_logits[i] = bfloat(g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto weights_tile = b.slice(0, tile * C);
        op.run(a_slice, weights_tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto dest = Matrix<threadgroup float>(grad_tile, dextents<int, 2>(64, M));
    acc.store(dest);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < M * 64; i += 128) {
        uint row = row_tile * M + i / 64;
        if (row < ROWS) partial[(col_tile * ROWS + row) * 64 + i % 64] = grad_tile[i];
    }
"""

_fwd = mx.fast.metal_kernel(
    name="linear_cross_entropy_tiles", input_names=["x", "weight", "targets"],
    output_names=["partial", "chosen"], source=_FORWARD, header=_HEADER,
)
_bwd = mx.fast.metal_kernel(
    name="linear_cross_entropy_dhidden", input_names=["x", "weight", "targets", "lse", "dy"],
    output_names=["partial"], source=_BWD, header=_HEADER,
)

def supports_tiled_loss():
    version = platform.mac_ver()[0].partition(".")[0]
    return (version.isdecimal() and int(version) >= 27 and mx.metal.is_available()
            and mx.device_info().get("architecture", "").startswith("applegpu_g17"))


@lru_cache(maxsize=16)
def _tiled_loss(rows, vocab):
    chunk, tile_width = 1024, 128
    tiles = (vocab + chunk - 1) // chunk
    row_tiles = (rows + 15) // 16

    def launch(op, inputs, shapes):
        return op(
            inputs=inputs, output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes),
            template=[("ROWS", rows), ("VOCAB", vocab), ("C", tile_width), ("CHUNK", chunk)],
            grid=(row_tiles * 128, tiles, 1), threadgroup=(128, 1, 1),
        )

    @mx.custom_function
    def run(x, w, targets):
        partial, chosen = launch(_fwd, [x, w, targets], [(tiles, rows)] * 2)
        lse = mx.logsumexp(partial, axis=0)
        return lse - chosen.sum(axis=0), lse

    @run.vjp
    def vjp(primals, cotangents, outputs):
        x, w, targets = primals
        dy, _ = cotangents
        _, lse = outputs
        partial, = launch(_bwd, [x, w, targets, lse, dy], [(tiles, rows, 64)])
        grad = partial.sum(axis=0).astype(mx.bfloat16)
        return mx.pad(grad, [(0, x.shape[0] - rows), (0, 0)]), mx.zeros_like(w), mx.zeros_like(targets)

    return run, row_tiles * 16, tiles * chunk


def tiled_cross_entropy(hidden, weight, targets):
    """Return per-token losses for 64-wide features and a frozen BF16 head."""
    rows, vocab = hidden.shape[0], weight.shape[0]
    run, padded_rows, padded_vocab = _tiled_loss(rows, vocab)
    x = mx.pad(hidden.astype(mx.bfloat16), [(0, padded_rows - rows), (0, 0)])
    w = mx.pad(mx.stop_gradient(weight), [(0, padded_vocab - vocab), (0, 0)])
    return run(x, w, mx.stop_gradient(targets))[0]
