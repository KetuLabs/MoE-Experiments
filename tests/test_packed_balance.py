"""The load-balancing loss of the packed_train loops must ignore padding.

    python -m unittest tests.test_packed_balance
"""

import unittest
from unittest import mock

import torch
from transformers import GPTNeoForCausalLM

from moe import packed_train
from moe.losses import load_balance_loss
from moe.model import replace_mlps
from tests._tiny import EOS, model_config

LENGTHS = ((5, 40, 17, 64), (64, 2, 9, 30), (12, 12, 50, 3), (33, 64, 1, 8), (7, 21, 60, 0), (64, 64, 64, 64))


def tiny_moe(**options):
    torch.manual_seed(0)
    return replace_mlps(GPTNeoForCausalLM(model_config(dropout=0.0, **options)), [4, 4], k=2)


def story_batch(lengths, seed=0, length=64):
    """Right-padded (ids, labels, scored), like story_slabs yields. Length 0 = a filler row."""
    ids = torch.randint(0, EOS, (len(lengths), length), generator=torch.Generator().manual_seed(seed))
    real = torch.arange(length) < torch.tensor(lengths)[:, None]
    ids = ids.masked_fill(~real, EOS)
    return ids, ids.masked_fill(~real, -100), real[:, 1:].sum().item()


class Balance(unittest.TestCase):
    def test_padding_is_ignored(self):
        model = tiny_moe().train()
        ids, labels, _ = story_batch(LENGTHS[0])
        balance, _ = packed_train._track_balance(model.transformer.h, labels)
        outputs = []
        for block in model.transformer.h:
            block.mlp.router.register_forward_hook(lambda _m, _a, out: outputs.append(out))
        model(input_ids=ids)
        real = labels != -100
        for value, (logits, _, choices) in zip(balance, outputs, strict=True):
            # The original unpadded formula, applied to the real tokens alone.
            shares = torch.stack([(choices[real] == e).float().mean() for e in range(4)])
            expected = 4 * (shares * logits[real].softmax(-1).mean(0)).sum()
            torch.testing.assert_close(value, expected)

    def test_without_padding_matches_packed_formula(self):
        model = tiny_moe().train()
        ids, labels, _ = story_batch(LENGTHS[-1])
        masked, _ = packed_train._track_balance(model.transformer.h, labels)
        packed, _ = packed_train._track_balance(model.transformer.h)
        model(input_ids=ids)
        torch.testing.assert_close(torch.stack(masked), torch.stack(packed))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaGraph(unittest.TestCase):
    def test_fit_stories_masks_every_replayed_batch(self):
        """Batches with different padding: the captured step must use each batch's own mask."""
        from moe.fast_train import _set_training_backend

        model = tiny_moe(hidden=64, heads=16, vocab=50_257).cuda()
        _set_training_backend(model, "triton")
        seen, expected, tracked, latest = [], [], [], {}
        track = packed_train._track_balance

        def spy(blocks, labels=None):
            balance, hooks = track(blocks, labels)
            tracked.append(balance)
            for i, block in enumerate(blocks):
                hooks.append(block.mlp.router.register_forward_hook(
                    lambda _m, _a, out, i=i: latest.__setitem__(i, (out[0].detach(), out[2]))))
            return balance, hooks

        def slabs():
            for step, lengths in enumerate(LENGTHS * 2):
                ids, labels, scored = story_batch(lengths, seed=step)
                self.labels = labels.cuda()
                yield ids.cuda(), self.labels, scored

        def validation():  # runs after every step (eval_every=1); reads what that step computed
            seen.append(torch.stack(tracked[0]).detach().clone())
            expected.append(torch.stack([load_balance_loss(*latest[i], self.labels != -100) for i in range(2)]))
            return 0.0

        with mock.patch.object(packed_train, "_track_balance", spy):
            history = packed_train.fit_stories(
                model, slabs(), batch_size=4, context_length=64, learning_rate=1e-3, eval_every=1,
                validation_fn=validation, balance_weight=0.01)
        self.assertEqual(len(history), 2 * len(LENGTHS))
        self.assertTrue(all(torch.isfinite(torch.tensor(row[1])) for row in history))
        torch.testing.assert_close(torch.stack(seen), torch.stack(expected))
        self.assertFalse(any(block.mlp.router._forward_hooks for block in model.transformer.h))


if __name__ == "__main__":
    unittest.main()
