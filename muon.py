"""Muon for the expert weight matrices, with AdamW for everything else.

Muon keeps a Nesterov momentum buffer per matrix and replaces each update
with the nearest semi-orthogonal matrix, found by five Newton–Schulz
iterations. Updates are scaled by 0.2 * sqrt(max(rows, cols)), so their RMS
matches a typical AdamW update and the AdamW learning rate carries over.
Routers, biases, and LayerNorm parameters use AdamW. All matrices of a given
shape share one batched iteration, so the expert stacks of every layer cost
fifteen matrix multiplies in total.
"""

import itertools
import math

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

_NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)


def _is_expert_matrix(name, value):
    return value.ndim == 3 and name.rsplit(".", 1)[-1] in {"up_weight", "down_weight"}


def orthogonalize(x, steps=5):
    """Approximately map each matrix in a (..., m, n) stack with m <= n to U V^T."""
    a, b, c = _NEWTON_SCHULZ
    x = x / (mx.sqrt((x * x).sum(axis=(-2, -1), keepdims=True)) + 1e-7)
    for _ in range(steps):
        gram = x @ x.swapaxes(-1, -2)
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x


class MuonWithAdamW:
    """Muon for 3-D expert weight stacks and AdamW for the other parameters.

    Use it like an MLX optimizer for the training step: set
    ``learning_rate`` each step and call ``apply_gradients``. ``state`` holds
    every array the step changes, for ``mx.compile``.
    """

    def __init__(self, parameters, learning_rate, weight_decay=0.01, momentum=0.95, ns_steps=5):
        flat = tree_flatten(parameters)
        self.matrices = [name for name, value in flat if _is_expert_matrix(name, value)]
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.adamw = optim.AdamW(learning_rate=learning_rate, weight_decay=weight_decay, bias_correction=True)
        self.adamw.init(self._others(parameters))
        self.state = {
            "learning_rate": mx.array(learning_rate, mx.float32),
            "buffers": {name: mx.zeros_like(value) for name, value in flat if name in self.matrices},
            "adamw": self.adamw.state,
        }

    @property
    def learning_rate(self):
        return self.state["learning_rate"]

    @learning_rate.setter
    def learning_rate(self, value):
        self.state["learning_rate"] = mx.array(value, mx.float32)
        self.adamw.learning_rate = value

    def _others(self, tree):
        return tree_unflatten([(k, v) for k, v in tree_flatten(tree) if k not in self.matrices])

    def apply_gradients(self, gradients, parameters):
        """Return updated parameters; ``gradients`` should already be clipped."""
        grads = dict(tree_flatten(gradients))
        params = dict(tree_flatten(parameters))
        updated = dict(tree_flatten(self.adamw.apply_gradients(self._others(gradients),
                                                               self._others(parameters))))

        # Nesterov momentum, then orient every matrix wide (rows <= cols).
        oriented = {}
        for name in self.matrices:
            buffer = self.momentum * self.state["buffers"][name] + grads[name]
            self.state["buffers"][name] = buffer
            step = grads[name] + self.momentum * buffer
            oriented[name] = step if step.shape[-2] <= step.shape[-1] else step.swapaxes(-1, -2)

        groups = {}
        for name, step in oriented.items():
            groups.setdefault(step.shape[-2:], []).append(name)
        lr = self.state["learning_rate"]
        for shape, names in groups.items():
            stacked = orthogonalize(mx.concatenate([oriented[n] for n in names]), self.ns_steps)
            scale = 0.2 * math.sqrt(max(shape))
            ends = list(itertools.accumulate(oriented[n].shape[0] for n in names))[:-1]
            for name, part in zip(names, mx.split(stacked, ends), strict=True):
                if part.shape != params[name].shape:
                    part = part.swapaxes(-1, -2)
                updated[name] = params[name] * (1 - lr * self.weight_decay) - (lr * scale) * part
        return tree_unflatten(list(updated.items()))
