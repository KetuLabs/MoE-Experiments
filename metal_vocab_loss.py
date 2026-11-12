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

_FUSED = r"""
    // One pass computes the loss statistics and the hidden-state gradient.
    // As in FlashAttention, each row keeps a running maximum m, the sum
    // s = sum exp(l - m), and acc = sum exp(l - m) * w, rescaled when m
    // grows. The host merges chunks, so backward never recomputes logits.
    //
    // Each SIMD group is an independent worker over its own vocabulary chunk
    // for the threadgroup's 16 rows. Everything per element stays in the
    // matrix unit's registers: the logits, masking, exp, and the row
    // reductions. The BF16 probabilities feed the gradient matmul directly as
    // its left input, so only 16 per-row statistics use threadgroup memory.
    constexpr int M = 16;
    constexpr int CAP = M * C / 16;   // room for each lane's M * C / 32 elements
    constexpr int ACAP = M * 64 / 16;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row_tile = threadgroup_position_in_grid.x;
    const uint chunk = threadgroup_position_in_grid.y * 4 + sg;
    const int base = int(chunk * CHUNK);
    threadgroup float state_all[4][5][M];
    threadgroup uint labels[M];
    threadgroup float* m = state_all[sg][0];
    threadgroup float* s = state_all[sg][1];
    threadgroup float* value = state_all[sg][2];
    threadgroup float* scale = state_all[sg][3];
    threadgroup float* reduced = state_all[sg][4];
    if (sg == 0 && lane < M) {
        uint row = row_tile * M + lane;
        labels[lane] = row < ROWS ? uint(targets[row]) : 0u;
    }
    if (lane < M) {
        m[lane] = -INFINITY;
        s[lane] = 0.0f;
        value[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto xa = Matrix<device bfloat>(const_cast<device bfloat*>(x) + row_tile * M * 64, dextents<int, 2>(64, M));
    auto wa = Matrix<device bfloat>(const_cast<device bfloat*>(weight) + chunk * CHUNK * 64, dextents<int, 2>(64, CHUNK));
    auto x_tile = xa.slice(0, 0);
    auto w_first = wa.slice(0, 0);
    constexpr auto logit_desc = matmul2d_descriptor(M, C, 64, false, true);
    matmul2d<logit_desc, execution_simdgroup> logit_op;
    constexpr auto grad_desc = matmul2d_descriptor(M, 64, C, false, false, true,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<grad_desc, execution_simdgroup> grad_op;
    using XT = metal::remove_addrspace_t<decltype(x_tile)>;
    using WT = metal::remove_addrspace_t<decltype(w_first)>;
    auto logits = logit_op.template get_destination_cooperative_tensor<XT, WT, float>();
    auto probs = logit_op.template get_destination_cooperative_tensor<XT, WT, bfloat>();
    auto rows = logit_op.template get_row_reduction_destination_cooperative_tensor<XT, WT, float>();
    using PT = metal::remove_addrspace_t<decltype(grad_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(probs))>;
    auto acc = grad_op.template get_destination_cooperative_tensor<PT, WT, float>();

    // The element layout is the same for every tile, so look it up once.
    ushort erow[CAP];
    ushort ecol[CAP];
    int etarget[CAP];   // tile * C at which this element is its row's target
    for (uint16_t i = 0; i < logits.get_capacity(); ++i) {
        if (!logits.is_valid_element(i)) continue;
        auto at = logits.get_multidimensional_index(i);
        erow[i] = at[1];
        ecol[i] = at[0];
        etarget[i] = int(labels[at[1]]) - base - int(at[0]);
    }
    ushort arow[ACAP];
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            arow[i] = acc.get_multidimensional_index(i)[1];
            acc[i] = 0.0f;
        }
    }

    for (uint tile = 0; tile < CHUNK / C; ++tile) {
        const uint offset = chunk * CHUNK + tile * C;
        if (offset >= VOCAB) break;
        const bool partial = offset + C > VOCAB;
        const int start = int(tile * C);
        auto w_tile = wa.slice(0, tile * C);
        logit_op.run(x_tile, w_tile, logits);
        for (uint16_t i = 0; i < logits.get_capacity(); ++i) {
            if (!logits.is_valid_element(i)) continue;
            float l = float(bfloat(logits[i]));
            if (partial && offset + ecol[i] >= VOCAB) l = -INFINITY;
            logits[i] = l;
            if (etarget[i] == start) value[erow[i]] = l;
        }
        reduce_rows(logits, rows, reduction_operation::max, -INFINITY);
        for (uint16_t i = 0; i < rows.get_capacity(); ++i) {
            if (rows.is_valid_element(i)) reduced[rows.get_multidimensional_index(i)[0]] = rows[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < M) {
            const float next = max(m[lane], reduced[lane]);
            scale[lane] = fast::exp(m[lane] - next);
            m[lane] = next;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < logits.get_capacity(); ++i) {
            if (!logits.is_valid_element(i)) continue;
            const float p = fast::exp(logits[i] - m[erow[i]]);
            logits[i] = p;
            probs[i] = bfloat(p);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] *= scale[arow[i]];
        }
        auto left = grad_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(probs);
        grad_op.run(left, w_tile, acc);
        reduce_rows(logits, rows, reduction_operation::sum, 0.0f);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < rows.get_capacity(); ++i) {
            if (rows.is_valid_element(i)) reduced[rows.get_multidimensional_index(i)[0]] = rows[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < M) s[lane] = s[lane] * scale[lane] + reduced[lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint valid_rows = min(uint(M), uint(ROWS) - row_tile * M);
    auto dest = Matrix<device float>(partial + (chunk * ROWS + row_tile * M) * 64, dextents<int, 2>(64, valid_rows));
    acc.store(dest);
    if (lane < valid_rows) {
        const uint at = chunk * ROWS + row_tile * M + lane;
        maxes[at] = m[lane];
        sums[at] = s[lane];
        chosen[at] = value[lane];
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


# Vocabulary columns per threadgroup in the loss-only evaluation kernel.
_EVAL_CHUNK = 1024
# The training kernel runs one SIMD-group worker per vocabulary chunk. The
# vocabulary is split into _SIMD_CHUNKS equal chunks (four per threadgroup),
# so each worker has similar work for any vocabulary size. On an M5 Pro, 8
# chunks of 32-column tiles measured fastest; 16- and 64-column tiles and 16
# or more chunks were slower.
_SIMD_CHUNKS = 8
_SIMD_TILE = 32


def _simd_chunk(vocab):
    return -(-vocab // (_SIMD_CHUNKS * _SIMD_TILE)) * _SIMD_TILE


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
        # Four SIMD-group workers per threadgroup, one vocabulary chunk each.
        shapes = [(_SIMD_CHUNKS, rows)] * 3 + [(_SIMD_CHUNKS, rows, 64)]
        maxes, sums, chosen, partial = _fused(
            inputs=[x, w, targets], output_shapes=shapes, output_dtypes=[mx.float32] * 4,
            template=[("ROWS", rows), ("VOCAB", vocab), ("C", _SIMD_TILE), ("CHUNK", _simd_chunk(vocab))],
            grid=((rows + 15) // 16 * 128, _SIMD_CHUNKS // 4, 1), threadgroup=(128, 1, 1),
        )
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

    padded = max(-(-vocab // _EVAL_CHUNK) * _EVAL_CHUNK, _SIMD_CHUNKS * _simd_chunk(vocab))
    return loss_only, with_grad, (rows + 15) // 16 * 16, padded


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
