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
template <int L>
float lanes_max(float x) {
    for (int mask = L / 2; mask > 0; mask /= 2) x = max(x, simd_shuffle_xor(x, mask));
    return x;
}
template <int L>
float lanes_sum(float x) {
    for (int mask = L / 2; mask > 0; mask /= 2) x += simd_shuffle_xor(x, mask);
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

_FUSED = r"""
    // One pass computes the loss statistics and the hidden-state gradient.
    // As in FlashAttention, each row keeps a running maximum m, the sum
    // s = sum exp(l - m), and acc = sum exp(l - m) * w over this vocabulary
    // chunk. When m increases, the row's s and acc are rescaled. The host
    // merges chunks, so the logits are never recomputed in backward.
    constexpr int L = 128 / M;  // lanes per row
    uint lane = thread_position_in_threadgroup.x;
    uint row_tile = threadgroup_position_in_grid.x;
    uint col_tile = threadgroup_position_in_grid.y;
    uint local_row = lane / L;
    uint row = row_tile * M + local_row;
    uint sublane = lane % L;
    uint label = row < ROWS ? targets[row] : 0;
    threadgroup float buf[M * C];
    threadgroup bfloat probs[M * C];
    threadgroup float row_scale[M];

    auto a = Matrix<threadgroup bfloat>(probs, dextents<int, 2>(C, M));
    auto b = Matrix<device bfloat>(const_cast<device bfloat*>(weight) + col_tile * CHUNK * 64, dextents<int, 2>(64, CHUNK));
    auto a_slice = a.slice(0, 0);
    auto b_slice = b.slice(0, 0);
    constexpr auto desc = matmul2d_descriptor(M, 64, C, false, false, true,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a_slice)>,
        metal::remove_addrspace_t<decltype(b_slice)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    float m = -INFINITY;
    float s = 0.0f;
    float value = 0.0f;
    for (uint tile = 0; tile < CHUNK / C; ++tile) {
        uint offset = col_tile * CHUNK + tile * C;
        if (offset >= VOCAB) break;
        project_logits<M, C>(x + row_tile * M * 64, weight + offset * 64, buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* row_data = buf + local_row * C;
        threadgroup bfloat* row_probs = probs + local_row * C;
        float tile_max = -INFINITY;
        for (uint col = sublane; col < C; col += L) {
            if (offset + col < VOCAB) tile_max = max(tile_max, float(bfloat(row_data[col])));
        }
        float next = max(m, lanes_max<L>(tile_max));
        float rescale = fast::exp(m - next);
        s *= rescale;
        for (uint col = sublane; col < C; col += L) {
            float p = 0.0f;
            if (offset + col < VOCAB) {
                p = fast::exp(float(bfloat(row_data[col])) - next);
                s += p;
            }
            row_probs[col] = bfloat(p);
        }
        m = next;
        if (sublane == 0) {
            row_scale[local_row] = rescale;
            if (label >= offset && label < offset + C) value = float(bfloat(row_data[label - offset]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] *= row_scale[acc.get_multidimensional_index(i)[1]];
        }
        auto weights_tile = b.slice(0, tile * C);
        op.run(a_slice, weights_tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s = lanes_sum<L>(s);
    auto dest = Matrix<threadgroup float>(buf, dextents<int, 2>(64, M));
    acc.store(dest);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sublane == 0 && row < ROWS) {
        maxes[col_tile * ROWS + row] = m;
        sums[col_tile * ROWS + row] = s;
        chosen[col_tile * ROWS + row] = value;
    }
    for (uint i = lane; i < M * 64; i += 128) {
        uint r = row_tile * M + i / 64;
        if (r < ROWS) partial[(col_tile * ROWS + r) * 64 + i % 64] = buf[i];
    }
"""

_fused = mx.fast.metal_kernel(
    name="linear_cross_entropy_fused", input_names=["x", "weight", "targets"],
    output_names=["maxes", "sums", "chosen", "partial"], source=_FUSED, header=_HEADER,
)
_fwd = mx.fast.metal_kernel(
    name="linear_cross_entropy_tiles", input_names=["x", "weight", "targets"],
    output_names=["partial", "chosen"], source=_FORWARD, header=_HEADER,
)

def supports_tiled_loss():
    version = platform.mac_ver()[0].partition(".")[0]
    return (version.isdecimal() and int(version) >= 27 and mx.metal.is_available()
            and mx.device_info().get("architecture", "").startswith("applegpu_g17"))


# Vocabulary columns per threadgroup. The fused training kernel merges a
# 64-wide FP32 accumulator per chunk on the host, so it prefers fewer, larger
# chunks. The loss-only kernel prefers more parallel work.
_EVAL_CHUNK = 1024
_TRAIN_CHUNK = 4096
# Token rows per threadgroup in the fused kernel (16 or 32). On an M5 Pro, 32
# rows reuse each head tile more but run slower: the exp work dominates.
_TRAIN_ROWS = 16


@lru_cache(maxsize=16)
def _tiled_loss(rows, vocab):
    tile_width = 128

    def launch(op, inputs, shapes, chunk, tile_rows, extra=()):
        return op(
            inputs=inputs, output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes),
            template=[("ROWS", rows), ("VOCAB", vocab), ("C", tile_width), ("CHUNK", chunk), *extra],
            grid=((rows + tile_rows - 1) // tile_rows * 128, (vocab + chunk - 1) // chunk, 1),
            threadgroup=(128, 1, 1),
        )

    def loss_only(x, w, targets):
        tiles = (vocab + _EVAL_CHUNK - 1) // _EVAL_CHUNK
        partial, chosen = launch(_fwd, [x, w, targets], [(tiles, rows)] * 2, _EVAL_CHUNK, 16)
        return mx.logsumexp(partial, axis=0) - chosen.sum(axis=0)

    @mx.custom_function
    def with_grad(hidden, x, w, targets):
        # `hidden` is the unpadded input in its own dtype. The kernel reads the
        # padded BF16 copy `x`, and backward returns the gradient to `hidden`.
        tiles = (vocab + _TRAIN_CHUNK - 1) // _TRAIN_CHUNK
        maxes, sums, chosen, partial = launch(
            _fused, [x, w, targets], [(tiles, rows)] * 3 + [(tiles, rows, 64)], _TRAIN_CHUNK,
            _TRAIN_ROWS, [("M", _TRAIN_ROWS)])
        peak = maxes.max(axis=0)
        scale = mx.exp(maxes - peak)
        total = (sums * scale).sum(axis=0)
        # exp(m_c - lse) puts every chunk's accumulator on the full softmax.
        weights = scale / total
        expected = (weights[..., None] * partial).sum(axis=0)
        grad = expected - w[targets].astype(mx.float32)
        return peak + mx.log(total) - chosen.sum(axis=0), grad

    @with_grad.vjp
    def vjp(primals, cotangents, outputs):
        hidden, x, w, targets = primals
        dy, _ = cotangents
        _, grad = outputs
        grad = (dy[:, None] * grad).astype(hidden.dtype)
        return grad, mx.zeros_like(x), mx.zeros_like(w), mx.zeros_like(targets)

    chunk = max(_EVAL_CHUNK, _TRAIN_CHUNK)
    tile_rows = max(16, _TRAIN_ROWS)
    return loss_only, with_grad, (rows + tile_rows - 1) // tile_rows * tile_rows, (vocab + chunk - 1) // chunk * chunk


def tiled_cross_entropy(hidden, weight, targets, *, with_grad=True):
    """Return per-token losses for 64-wide features and a frozen BF16 head.

    With ``with_grad`` the kernel also accumulates the hidden-state gradient
    in the same pass, so backward only scales it. Pass False for evaluation.
    """
    rows, vocab = hidden.shape[0], weight.shape[0]
    loss_only, fused, padded_rows, padded_vocab = _tiled_loss(rows, vocab)
    x = mx.pad(mx.stop_gradient(hidden).astype(mx.bfloat16), [(0, padded_rows - rows), (0, 0)])
    w = mx.pad(mx.stop_gradient(weight), [(0, padded_vocab - vocab), (0, 0)])
    targets = mx.stop_gradient(targets)
    if not with_grad:
        return loss_only(x, w, targets)
    return fused(hidden, x, w, targets)[0]
