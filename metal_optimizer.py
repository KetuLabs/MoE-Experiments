"""Fused global-norm gradient clipping and AdamW for many small FP32 tensors.

MLX's ``clip_grad_norm`` plus ``AdamW.update`` launches a few kernels per
parameter tensor. The MoE has 64 small trainable tensors, so those launches
cost more than the arithmetic. Here one kernel sums the squared gradients of
up to 28 tensors, and one kernel updates four tensors at a time (Metal allows
31 buffers per kernel). The math and the optimizer state match MLX's AdamW.
"""

from functools import lru_cache

import mlx.core as mx
from mlx.utils import tree_map

_SUMSQ_GROUP = 28
_UPDATE_GROUP = 4
_THREADS = 256
_BLOCKS = 16


# MLX may pass small inputs in the constant address space, so each tensor
# gets its own generated loop instead of a shared pointer.
@lru_cache(maxsize=None)
def _sumsq_kernel(count):
    body = "\n".join(f"""
    {'if' if i == 0 else 'else if'} (t == {i}) {{
        for (uint i = thread_position_in_grid.x; i < sizes[{i}]; i += STRIDE) acc += g{i}[i] * g{i}[i];
    }}""" for i in range(count))
    source = f"""
    // One threadgroup row per tensor; blocks stride across its elements.
    const uint t = threadgroup_position_in_grid.y;
    float acc = 0.0f;
{body}
    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0) atomic_fetch_add_explicit(&out[0], acc, memory_order_relaxed);
    """
    return mx.fast.metal_kernel(
        name=f"fused_grad_sumsq_{count}", input_names=[f"g{i}" for i in range(count)] + ["sizes"],
        output_names=["out"], source=source.replace("STRIDE", str(_BLOCKS * _THREADS)),
        atomic_outputs=True)


@lru_cache(maxsize=None)
def _update_kernel(count):
    body = "\n".join(f"""
    {'if' if i == 0 else 'else if'} (t == {i}) {{
        for (uint i = thread_position_in_grid.x; i < sizes[{i}]; i += STRIDE) {{
            const float grad = g{i}[i] * normalizer;
            const float m_new = b1 * m{i}[i] + (1.0f - b1) * grad;
            const float v_new = b2 * v{i}[i] + (1.0f - b2) * grad * grad;
            mo{i}[i] = m_new;
            vo{i}[i] = v_new;
            po{i}[i] = p{i}[i] * (1.0f - lr * wd) - c1 * m_new / (sqrt(v_new) * c2 + eps);
        }}
    }}""" for i in range(count))
    source = f"""
    // scalars: lr, lr / (1 - b1^t), rsqrt(1 - b2^t), b1, b2, eps, weight decay, max norm.
    const uint t = threadgroup_position_in_grid.y;
    const float lr = scalars[0], c1 = scalars[1], c2 = scalars[2];
    const float b1 = scalars[3], b2 = scalars[4], eps = scalars[5], wd = scalars[6];
    const float normalizer = min(scalars[7] / (sqrt(sumsq[0]) + 1.0e-6f), 1.0f);
{body}
    """
    inputs = [f"{kind}{i}" for i in range(count) for kind in ("p", "g", "m", "v")]
    outputs = [f"{kind}{i}" for i in range(count) for kind in ("po", "mo", "vo")]
    return mx.fast.metal_kernel(
        name=f"fused_adamw_{count}", input_names=inputs + ["sizes", "scalars", "sumsq"],
        output_names=outputs, source=source.replace("STRIDE", str(_BLOCKS * _THREADS)))


def _launch_grid(count):
    return dict(grid=(_BLOCKS * _THREADS, count, 1), threadgroup=(_THREADS, 1, 1))


def supports_fused_adamw(optimizer, gradients):
    from mlx.optimizers import AdamW
    leaves = []
    tree_map(lambda g: leaves.append(g), gradients)
    return (type(optimizer) is AdamW and mx.metal.is_available()
            and all(g.dtype == mx.float32 for g in leaves))


def clip_and_adamw(optimizer, gradients, parameters, max_norm):
    """Clip ``gradients`` to ``max_norm`` by global norm and apply ``optimizer``.

    Equivalent to ``optimizer.apply_gradients(clip_grad_norm(gradients,
    max_norm)[0], parameters)`` for MLX's AdamW. Returns the updated parameter
    tree and updates the optimizer state in place.
    """
    if not optimizer._initialized:
        optimizer.init(gradients)
    optimizer.state["step"] = optimizer.step + 1
    entries = []
    tree_map(lambda g, p, s: entries.append((g, p, s)), gradients, parameters, optimizer.state)

    norm = mx.zeros((1,), mx.float32)
    for start in range(0, len(entries), _SUMSQ_GROUP):
        group = entries[start:start + _SUMSQ_GROUP]
        sizes = mx.array([g.size for g, _, _ in group], mx.uint32)
        part, = _sumsq_kernel(len(group))(
            inputs=[g for g, _, _ in group] + [sizes], output_shapes=[(1,)],
            output_dtypes=[mx.float32], init_value=0, **_launch_grid(len(group)))
        norm = norm + part

    b1, b2 = optimizer.betas
    lr = optimizer.learning_rate.astype(mx.float32)
    step = optimizer.step.astype(mx.float32)
    if optimizer.bias_correction:
        c1, c2 = lr / (1 - b1 ** step), mx.rsqrt(1 - b2 ** step)
    else:
        c1, c2 = lr, mx.array(1.0)
    scalars = mx.stack([lr, c1, c2, *(mx.array(x, mx.float32) for x in
                        (b1, b2, optimizer.eps, optimizer.weight_decay, max_norm))])

    updated = []
    for start in range(0, len(entries), _UPDATE_GROUP):
        group = entries[start:start + _UPDATE_GROUP]
        inputs, shapes = [], []
        for g, p, s in group:
            inputs += [p, g, s["m"], s["v"]]
            shapes += [p.shape] * 3
        sizes = mx.array([g.size for g, _, _ in group], mx.uint32)
        outs = _update_kernel(len(group))(
            inputs=inputs + [sizes, scalars, norm], output_shapes=shapes,
            output_dtypes=[mx.float32] * len(shapes), **_launch_grid(len(group)))
        for k, (_, _, s) in enumerate(group):
            new_p, s["m"], s["v"] = outs[3 * k:3 * k + 3]
            updated.append(new_p)

    results = iter(updated)
    return tree_map(lambda g: next(results), gradients)
