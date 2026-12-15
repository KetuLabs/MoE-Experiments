import unittest
from copy import deepcopy

import torch
from torch.nn import functional as F

from moe.model import Mixture, Router


def _relative(actual, expected):
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TritonTrainingKernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20)
        # The PyTorch references must run in full FP32. Another suite in the same process
        # (runner.setup_cuda) may have switched TF32 on, which would loosen them past these tolerances.
        self._tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    def tearDown(self):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self._tf32

    def test_vocab_loss_and_tied_weight_gradient(self):
        from moe.kernels.loss import linear_cross_entropy

        vocab = 50_257
        weight = (0.2 * torch.randn(vocab, 64, device="cuda")).requires_grad_()
        hidden = (0.2 * torch.randn(1_027, 64, device="cuda")).requires_grad_()
        targets = torch.randint(vocab, (len(hidden),), device="cuda")
        targets[::7] = -100
        targets[300:700] = -100  # a run of padding, moved behind the scored rows
        targets[-1] = vocab - 1

        # Share the vocabulary weight between the output head and input embeddings.
        embedding_loss = F.embedding(targets[1:4], weight).square().mean()
        actual = linear_cross_entropy(hidden, weight, targets)
        reference = F.cross_entropy((hidden.bfloat16() @ weight.bfloat16().T).float(), targets)
        torch.testing.assert_close(actual, reference)
        actual_grads = torch.autograd.grad(actual + embedding_loss, (hidden, weight), retain_graph=True)
        reference_grads = torch.autograd.grad(reference + embedding_loss, (hidden, weight))
        for grad, expected in zip(actual_grads, reference_grads):
            self.assertLess(_relative(grad, expected), 0.01)
        self.assertEqual(actual_grads[0][targets == -100].abs().max().item(), 0.0)
        with torch.no_grad():
            torch.testing.assert_close(linear_cross_entropy(hidden, weight, targets), reference)

    def test_frozen_vocab_loss_and_hidden_gradient(self):
        from moe.kernels.frozen_loss import frozen_cross_entropy

        weight = (0.2 * torch.randn(50_257, 64, device="cuda")).bfloat16()
        hidden = (0.5 * torch.randn(137, 64, device="cuda")).requires_grad_()
        labels = torch.randint(len(weight), (len(hidden),), device="cuda")
        labels[::9] = -100
        labels[-1] = len(weight) - 1
        actual = frozen_cross_entropy(hidden, weight, labels)
        expected = F.cross_entropy((hidden.bfloat16() @ weight.T).float(), labels)
        torch.testing.assert_close(actual, expected)
        dx, = torch.autograd.grad(actual, hidden)
        ref_dx, = torch.autograd.grad(expected, hidden)
        self.assertLess(_relative(dx, ref_dx), 0.01)
        with torch.no_grad():
            torch.testing.assert_close(frozen_cross_entropy(hidden, weight, labels), expected)

    def test_fused_router_matches_topk_softmax(self):
        for experts, k, tokens, width in ((2, 2, 37, 64), (4, 2, 4_096, 64), (8, 3, 300, 37), (4, 1, 100, 64)):
            with self.subTest(experts=experts, k=k):
                reference = Router(width, experts, k).cuda()
                fused = deepcopy(reference)
                x = torch.randn(2, tokens, width, device="cuda", requires_grad=True)
                ref_x = x.detach().clone().requires_grad_()
                mix = torch.randn(2, tokens, k, device="cuda")
                results = []
                for router, inputs, use_fused in ((fused, x, True), (reference, ref_x, False)):
                    logits, weights, choices = router(inputs, fused=use_fused)
                    # Weighted outputs plus a load-balancing style term on the raw logits.
                    loss = (weights * mix).sum() + 3 * logits.softmax(-1).mean((0, 1)).square().sum()
                    loss.backward()
                    results.append((logits, weights, choices))
                (logits, weights, choices), (ref_logits, ref_weights, ref_choices) = results
                torch.testing.assert_close(choices, ref_choices, rtol=0, atol=0)
                torch.testing.assert_close(logits, ref_logits, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(weights, ref_weights, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(x.grad, ref_x.grad, atol=1e-5, rtol=1e-5)
                for param, ref in zip(fused.parameters(), reference.parameters()):
                    torch.testing.assert_close(param.grad, ref.grad, atol=1e-4, rtol=1e-4)

    def _compare_experts(self, precision, check):
        from moe.kernels import experts as triton_moe

        previous = triton_moe.PRECISION
        triton_moe.PRECISION = precision
        try:
            # The last two are partitioned experts as replace_mlps builds them from TinyStories-1M's
            # 256-wide MLP: 8 experts of width 32, and 32 experts of width 8 (narrower than a tile).
            for experts, tokens, width, hidden in ((2, 19, 64, 128), (4, 173, 37, 59), (8, 4_096, 64, 128),
                                                   (8, 4_096, 64, 32), (32, 1_000, 64, 8)):
                with self.subTest(precision=precision, experts=experts):
                    reference = Mixture(width, width, experts, k=2, hidden_dim=hidden).cuda()
                    if experts == 4:
                        with torch.no_grad():
                            reference.router.gate.bias[-1] = -100  # one expert receives no tokens
                    optimized = deepcopy(reference)
                    optimized.use_triton = True
                    x = torch.randn(1, tokens, width, device="cuda", requires_grad=True)
                    ref_x = x.detach().clone().requires_grad_()
                    actual, expected = optimized(x), reference(ref_x)
                    grad = torch.randn_like(actual)
                    actual.backward(grad)
                    expected.backward(grad)
                    check(actual, expected, "activation")
                    check(x.grad, ref_x.grad, "activation")
                    for (name, param), ref in zip(optimized.named_parameters(), reference.parameters()):
                        kind = "gate_bias" if name == "router.gate.bias" else "parameter"
                        check(param.grad, ref.grad if ref.grad is not None else torch.zeros_like(ref), kind)
        finally:
            triton_moe.PRECISION = previous

    def test_routed_experts_match_reference_in_fp32(self):
        parameter = dict(atol=2e-4, rtol=1e-4)
        tolerances = {"activation": dict(atol=1e-5, rtol=1e-5), "parameter": parameter, "gate_bias": parameter}
        self._compare_experts("tf32x3", lambda got, want, kind: torch.testing.assert_close(
            got, want, **tolerances[kind]))

    def test_routed_experts_bf16_error(self):
        # With k=2 each token's two selected-logit gradients are equal and opposite, so the
        # gate-bias gradient is a sum of near-cancelling terms; BF16 rounding shows most there.
        # With 2 experts (both always chosen) it is ~100x smaller than the other gradients, and
        # the ~0.3% rounding of the expert outputs becomes a few percent of it.
        tolerances = {"activation": 1e-2, "parameter": 2e-2, "gate_bias": 5e-2}
        self._compare_experts("bf16", lambda got, want, kind: self.assertLess(
            _relative(got, want), tolerances[kind]))

    def test_attention_outputs_and_qkv_gradients(self):
        from moe.kernels.attention import causal_attention

        for length, window, padding in ((19, 19, False), (37, 8, True), (256, 256, True), (511, 256, True)):
            with self.subTest(length=length, window=window):
                qkv = torch.randn(2, 4, 3, length, 4, device="cuda", requires_grad=True)
                q, k, v = qkv.unbind(dim=2)
                positions = torch.arange(length, device="cuda")
                distance = positions[:, None] - positions
                visible = (distance >= 0) & (distance < window)
                floor = torch.finfo(torch.float32).min
                logits = (q @ k.transpose(-1, -2)).masked_fill(~visible, floor)
                mask = None
                if padding:
                    valid = positions < torch.tensor([length - 1, length // 2], device="cuda")[:, None]
                    mask = torch.where((distance >= 0) & valid[:, None, None], 0.0, floor)
                    logits = logits + mask

                actual = causal_attention(qkv, mask, window)
                expected = logits.softmax(-1) @ v
                torch.testing.assert_close(actual, expected, atol=6e-6, rtol=1e-5)
                grad = torch.randn_like(actual)
                dx, = torch.autograd.grad(actual, qkv, grad)
                ref_dx, = torch.autograd.grad(expected, qkv, grad)
                torch.testing.assert_close(dx, ref_dx, atol=3e-5, rtol=1e-5)

    def test_head_dim4_attention(self):
        from moe.kernels import attention as triton_attention
        from moe.kernels.attention import head_dim4_attention

        def reference(qkv, window):
            q, k, v = (t.transpose(1, 2) for t in qkv.double().unbind(2))
            positions = torch.arange(q.shape[2], device="cuda")
            distance = positions[:, None] - positions
            logits = (q @ k.transpose(-1, -2)).masked_fill(~((distance >= 0) & (distance < window)),
                                                            float("-inf"))
            return (logits.softmax(-1) @ v).transpose(1, 2)

        previous = triton_attention.PRECISION
        try:
            for precision, tolerance in (("tf32x3", 1e-5), ("tf32", 1e-2)):
                triton_attention.PRECISION = precision
                for batch, length, window in ((2, 19, 19), (2, 37, 8), (3, 256, 256), (2, 511, 256), (1, 100, 1)):
                    with self.subTest(precision=precision, length=length, window=window):
                        qkv = (2 * torch.randn(batch, length, 3, 16, 4, device="cuda")).requires_grad_()
                        actual = head_dim4_attention(qkv, window)
                        expected = reference(qkv, window)
                        grad = torch.randn_like(actual)
                        dx, = torch.autograd.grad(actual, qkv, grad)
                        ref_dx, = torch.autograd.grad(expected, qkv, grad.double())
                        self.assertLess(_relative(actual, expected), tolerance)
                        self.assertLess(_relative(dx, ref_dx), tolerance)
        finally:
            triton_attention.PRECISION = previous


if __name__ == "__main__":
    unittest.main()
