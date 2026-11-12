"""Numerical checks for the Metal expert dispatch, activation, and vocabulary loss."""

import unittest

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "Requires MLX with access to an Apple GPU")
class MetalTrainingKernelsTest(unittest.TestCase):
    def setUp(self):
        if not mx.metal.is_available():
            self.skipTest("Requires an Apple GPU")
        mx.set_default_device(mx.gpu)
        mx.random.seed(42)

    def test_dispatch_order_counts_and_gradients(self):
        from metal_routing import combine, dispatch_features, route_top2

        # A partial threadgroup, with ties and two experts receiving no routes.
        logits = mx.broadcast_to(mx.array([[1., 1., 0., 0.]]), (273, 4))
        for scores in (logits, mx.random.normal(logits.shape)):
            selected, order, experts, inverse, counts = route_top2(scores)
            expected = mx.argsort(-scores, axis=-1)[:, :2]
            self.assertTrue(mx.array_equal(selected, expected).item())
            self.assertTrue(mx.array_equal(experts, mx.sort(expected.flatten())).item())
            self.assertTrue(mx.array_equal(order[inverse], mx.arange(order.size)).item())
            expected_counts = (expected.flatten()[:, None] == mx.arange(4)).sum(axis=0)
            self.assertTrue(mx.array_equal(counts, expected_counts).item())

            x = mx.random.normal((scores.shape[0], 64))
            weights = mx.softmax(mx.take_along_axis(scores, selected, axis=-1), axis=-1)
            cotangent = mx.random.normal(x.shape)

            bias = mx.random.normal((4, 64))

            def reference(x, weights, bias):
                routed = x[order // 2] + bias[experts]
                return (routed[inverse].reshape(*weights.shape, 64) * weights[..., None]).sum(axis=1)

            def custom(x, weights, bias):
                return combine(dispatch_features(x, order, inverse), bias, experts, weights, inverse)

            actual, actual_grads = mx.vjp(custom, (x, weights, bias), (cotangent,))
            expected, expected_grads = mx.vjp(reference, (x, weights, bias), (cotangent,))
            for got, want in zip(actual + actual_grads, expected + expected_grads, strict=True):
                self.assertTrue(mx.allclose(got, want, atol=1e-5, rtol=1e-5).item())

    def test_fused_expert_activation_output_and_gradients(self):
        import mlx.nn as nn
        from metal_expert_activation import fused_activation

        x = mx.random.normal((273, 128))
        bias = 0.1 * mx.random.normal((4, 128))
        gamma = 1 + 0.1 * mx.random.normal((4, 128))
        beta = 0.1 * mx.random.normal((4, 128))
        expert = mx.arange(x.shape[0]) % 4
        cotangent = mx.random.normal(x.shape)

        def reference(x, bias, gamma, beta):
            normalized = mx.fast.layer_norm(nn.gelu(x + bias[expert]), None, None, eps=1e-5)
            return normalized * gamma[expert] + beta[expert]

        def custom(x, bias, gamma, beta):
            return fused_activation(x, bias, gamma, beta, expert)

        args = (x, bias, gamma, beta)
        actual, actual_grads = mx.vjp(custom, args, (cotangent,))
        expected, expected_grads = mx.vjp(reference, args, (cotangent,))
        for got, want in zip(actual + actual_grads, expected + expected_grads, strict=True):
            error = (mx.linalg.norm(got - want) / mx.linalg.norm(want)).item()
            self.assertLess(error, 2e-5)

    def test_tiled_vocab_loss_and_hidden_gradient(self):
        from metal_vocab_loss import supports_tiled_loss, tiled_cross_entropy

        if not supports_tiled_loss():
            self.skipTest("Tiled TensorOps requires an M5 GPU and macOS 27 or newer")
        # Partial token/vocabulary tiles and labels from both ends of the vocab.
        # The second case puts the largest logits in the last vocabulary chunk,
        # so the running maximum and the gradient accumulator must rescale.
        cases = []
        weight = (0.1 * mx.random.normal((2113, 64))).astype(mx.bfloat16)
        labels = mx.where(mx.arange(47) % 2 == 0, 0, 2112).astype(mx.int32)
        cases.append(("mild", mx.random.normal((47, 64)), weight, labels))
        weight = 0.3 * mx.random.normal((5000, 64))
        weight = mx.concatenate([weight[:-300], 4 * weight[-300:]]).astype(mx.bfloat16)
        cases.append(("late peak", 2 * mx.random.normal((300, 64)), weight,
                      mx.random.randint(0, 5000, (300,)).astype(mx.int32)))
        for name, hidden, weight, labels in cases:
            with self.subTest(name):
                cotangent = mx.random.uniform(0.05, 1., (hidden.shape[0],))
                head = weight.astype(mx.float32)

                def exact(x):
                    # FP32 softmax over the BF16-rounded logits the kernel uses.
                    # Logits pass through BF16 as a value only, without rounding
                    # the gradient.
                    logits = x @ head.T
                    logits = logits + mx.stop_gradient(logits.astype(mx.bfloat16).astype(mx.float32) - logits)
                    target = mx.take_along_axis(logits, labels[:, None], axis=-1)[:, 0]
                    return mx.logsumexp(logits, axis=-1) - target

                rounded = hidden.astype(mx.bfloat16).astype(mx.float32)
                tiled = lambda x: tiled_cross_entropy(x, weight, labels)
                (actual,), (actual_grad,) = mx.vjp(tiled, (hidden,), (cotangent,))
                (expected,), (expected_grad,) = mx.vjp(exact, (rounded,), (cotangent,))
                loss_only = tiled_cross_entropy(hidden, weight, labels, with_grad=False)
                self.assertTrue(mx.allclose(actual, expected, atol=3e-5, rtol=3e-5).item())
                self.assertTrue(mx.allclose(loss_only, expected, atol=3e-5, rtol=3e-5).item())
                error = (mx.linalg.norm(actual_grad - expected_grad) / mx.linalg.norm(expected_grad)).item()
                self.assertLess(error, 0.002)


if __name__ == "__main__":
    unittest.main()
