"""Checks for the Muon optimizer and the observed-vocabulary training softmax."""

import unittest

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "Requires MLX")
class TrainingMethodsTest(unittest.TestCase):
    def setUp(self):
        mx.random.seed(7)

    def test_orthogonalize_gives_near_unit_singular_values(self):
        from muon import orthogonalize

        x = mx.random.normal((5, 64, 128))
        singular = mx.linalg.svd(orthogonalize(x), stream=mx.cpu, compute_uv=False)
        # Five quintic Newton–Schulz steps land singular values in about [0.7, 1.2].
        self.assertGreater(singular.min().item(), 0.6)
        self.assertLess(singular.max().item(), 1.25)

    def test_muon_matches_per_matrix_reference(self):
        import math
        from mlx.utils import tree_flatten
        from muon import MuonWithAdamW, orthogonalize

        params = {"layers": [{"up_weight": mx.random.normal((4, 128, 64)),
                              "down_weight": mx.random.normal((3, 64, 128)),
                              "up_bias": mx.random.normal((4, 128))}]}
        grads = [{"layers": [{k: mx.random.normal(v.shape) for k, v in params["layers"][0].items()}]}
                 for _ in range(3)]
        optimizer = MuonWithAdamW(params, learning_rate=1e-2, weight_decay=0.1)
        actual = params
        reference = {k: v for k, v in tree_flatten(params) if k.endswith("weight")}
        buffers = {k: mx.zeros_like(v) for k, v in reference.items()}
        for g in grads:
            actual = optimizer.apply_gradients(g, actual)
            for name, grad in tree_flatten(g):
                if name not in reference:
                    continue
                buffers[name] = 0.95 * buffers[name] + grad
                step = grad + 0.95 * buffers[name]
                wide = step.shape[-2] > step.shape[-1]
                ortho = orthogonalize(step.swapaxes(-1, -2) if wide else step)
                ortho = ortho.swapaxes(-1, -2) if wide else ortho
                scale = 0.2 * math.sqrt(max(step.shape[-2:]))
                reference[name] = reference[name] * (1 - 1e-2 * 0.1) - 1e-2 * scale * ortho
        for name, value in tree_flatten(actual):
            if name in reference:
                self.assertLess(mx.abs(value - reference[name]).max().item(), 1e-5, name)
        self.assertEqual(optimizer.adamw.step.item(), 3)

    def test_observed_vocabulary_matches_restricted_softmax(self):
        import numpy as np
        from train_mlx import observed_vocabulary

        blocks = np.array([[5, 9, 9, 2], [2, 7, 5, 5]], dtype=np.uint16)
        token_ids, remap = observed_vocabulary(blocks, 12, chunk=3)
        self.assertEqual(token_ids.tolist(), [2, 5, 7, 9])
        labels = mx.array(blocks.reshape(-1).astype(np.int32))
        self.assertTrue(mx.array_equal(token_ids[remap[labels]], labels).item())

        logits = mx.random.normal((labels.size, 12))
        restricted = mx.fast.cross_entropy(logits[:, token_ids], remap[labels])
        masked = mx.where(mx.zeros((12,), mx.bool_).at[token_ids].add(True), logits, -mx.inf)
        expected = mx.logsumexp(masked, axis=-1) - mx.take_along_axis(logits, labels[:, None], axis=-1)[:, 0]
        self.assertTrue(mx.allclose(restricted, expected, atol=1e-5).item())


if __name__ == "__main__":
    unittest.main()
