"""Check the custom Metal attention output and all three input gradients."""

import unittest

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "Requires MLX with access to an Apple GPU")
class MetalAttentionTest(unittest.TestCase):
    def test_causal_and_sliding_window_attention(self):
        if not mx.metal.is_available():
            self.skipTest("Requires an Apple GPU")
        from metal_attention import causal_attention

        mx.set_default_device(mx.gpu)
        mx.random.seed(42)
        for length, window in ((131, 131), (320, 256), (320, 64), (512, 512)):
            with self.subTest(length=length, window=window):
                # Two batches and three heads, packed as (batch, time, 3, heads, 4).
                q, k, v = [mx.random.normal((2, length, 3, 4)) for _ in range(3)]
                q, k = 4 * q, 4 * k
                cotangent = mx.random.normal(q.shape)
                distance = mx.arange(length)[:, None] - mx.arange(length)[None, :]
                mask = (distance >= 0) & (distance < window)

                def reference(q, k, v):
                    # Use explicit FP32 reductions so TF32 matmuls cannot
                    # change the reference. The test sizes are small.
                    q, k, v = (tensor.transpose(0, 2, 1, 3) for tensor in (q, k, v))
                    scores = (q[..., :, None, :] * k[..., None, :, :]).sum(axis=-1)
                    probabilities = mx.softmax(mx.where(mask, scores, -float("inf")), axis=-1)
                    y = (probabilities[..., None] * v[..., None, :, :]).sum(axis=-2)
                    return y.transpose(0, 2, 1, 3)

                def packed(q, k, v):
                    return causal_attention(mx.stack([q, k, v], axis=2), window)

                actual, actual_grad = mx.vjp(packed, (q, k, v), (cotangent,))
                expected, expected_grad = mx.vjp(reference, (q, k, v), (cotangent,))
                for name, got, want in zip(
                    ("output", "dQ", "dK", "dV"), actual + actual_grad, expected + expected_grad, strict=True
                ):
                    relative_error = (mx.linalg.norm(got - want) / mx.linalg.norm(want)).item()
                    self.assertLess(relative_error, 2e-5, f"{name} relative L2 error")


if __name__ == "__main__":
    unittest.main()
