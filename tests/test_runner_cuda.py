"""GPU checks for the CUDA paths of run.py. Run on the cluster before turning the speedups on:

    python -m unittest tests.test_runner_cuda

fused_loss and triton_experts must compute what the default path computes (up to bf16 rounding),
and the compiled trainer must keep the router hooks working and stay reproducible.
"""

import os
import tempfile
import unittest
from copy import deepcopy

import torch

from moe.dataset import PadCollator, loaders_for
from moe.models import build_model
from moe.runner import autocast, lm_loss, set_seed, train, use_triton_experts
from tests._tiny import EOS, TOKENIZER, run_config, write_tokenized

# TinyStories-1M's widths (64 features, 4-wide heads, the full vocabulary) with fewer layers.
WIDE = dict(hidden=64, heads=16, layers=2, vocab=50_257, dropout=0.0)


def relative(actual, expected):
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaPaths(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        write_tokenized(self.dir, sizes=(256, 64, 64), vocab=WIDE["vocab"], max_length=70)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, **overrides):
        return run_config(self.dir, model_options=WIDE, num_experts_per_layer=[4, 4], top_k=2, batch_size=32,
                          **overrides)

    def batch(self):
        generator = torch.Generator().manual_seed(0)
        rows = [{"input_ids": torch.randint(0, EOS, (n,), generator=generator).tolist() + [EOS]}
                for n in (10, 63, 100, 37)]
        return {key: value.cuda() for key, value in PadCollator(EOS)(rows).items()}

    def loss_and_grads(self, model, batch, fused=False, bf16=True):
        model.zero_grad(set_to_none=True)
        with autocast("cuda") if bf16 else torch.autocast("cuda", enabled=False):
            loss = lm_loss(model, batch, fused)
        loss.backward()
        return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    def test_fused_loss_matches_standard(self):
        model = build_model(self.config()).cuda()
        batch = self.batch()
        loss, grads = self.loss_and_grads(model, batch)
        fused_loss, fused_grads = self.loss_and_grads(model, batch, fused=True)
        torch.testing.assert_close(fused_loss, loss, rtol=2e-3, atol=2e-3)
        self.assertEqual(grads.keys(), fused_grads.keys())
        for name in grads:
            self.assertLess(relative(fused_grads[name], grads[name]), 0.02, name)

    def test_triton_experts_match_pytorch(self):
        # Both bf16 paths are compared with the same model in full FP32 (no autocast, no TF32).
        # The PyTorch bf16 experts round after every op, so on some experts their gradients are
        # several percent off FP32; the kernels keep FP32 between their matmuls and land closer.
        model = build_model(self.config()).cuda()
        fast = deepcopy(model)
        self.assertTrue(use_triton_experts(fast, "cuda", True))
        batch = self.batch()
        tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            loss, grads = self.loss_and_grads(model, batch, bf16=False)
            fast_loss, fast_grads = self.loss_and_grads(fast, batch)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        torch.testing.assert_close(fast_loss, loss, rtol=5e-3, atol=5e-3)
        self.assertEqual(grads.keys(), fast_grads.keys())
        for name in grads:
            self.assertLess(relative(fast_grads[name], grads[name]), 0.03, name)

    def fit(self, cfg, run_dir=None):
        set_seed(cfg.seed)
        train_loader, valid_loader, _ = loaders_for(cfg, TOKENIZER)
        model = build_model(cfg)
        return train(model, train_loader, valid_loader, "cuda", cfg, run_dir=run_dir)

    def test_compiled_training_is_reproducible(self):
        # bf16 and index_add_ on CUDA are not bitwise deterministic: repeats agree closely, not exactly.
        first = self.fit(self.config(epochs=2))
        second = self.fit(self.config(epochs=2))
        for a, b in zip(first, second):
            self.assertAlmostEqual(a["valid_loss"], b["valid_loss"], delta=1e-2)
            self.assertTrue(torch.isfinite(torch.tensor(a["balance_loss"])))  # hooks survive torch.compile

    def test_speedups_train_like_the_default_path(self):
        default = self.fit(self.config(epochs=2))
        fast = self.fit(self.config(epochs=2, fused_loss=True, triton_experts=True))
        for a, b in zip(default, fast):
            self.assertAlmostEqual(a["valid_loss"], b["valid_loss"], delta=2e-2)

    def test_fused_loss_with_frozen_backbone(self):
        history = self.fit(self.config(epochs=1, fused_loss=True, train_full_model=False),
                           run_dir=os.path.join(self.dir, "run"))
        self.assertTrue(torch.isfinite(torch.tensor(history[-1]["valid_loss"])))


if __name__ == "__main__":
    unittest.main()
