"""The dense-vs-MoE comparison rests on: the size settings build the models they say, matched models
really match, and the probes score exactly. CPU only, offline: python -m unittest tests.test_probes
"""

import tempfile
import unittest
from collections import Counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from moe import probes
from moe.config import RunConfig
from moe.dataset import loaders_for
from moe.model import Mixture, parameter_counts
from moe.models import build_model
from moe.runner import score
from tests._tiny import EOS, TOKENIZER, run_config, write_tokenized


class CharTokenizer:
    """Stand-in tokenizer for the tiny 96-token model: one id per character."""
    pad_token_id = EOS
    eos_token_id = EOS

    def __call__(self, text):
        return SimpleNamespace(input_ids=[1 + ord(ch) % (EOS - 1) for ch in text])


class Tiny(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        write_tokenized(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, **overrides):
        return run_config(self.dir, **overrides)


class Sizes(Tiny):
    def mlp_widths(self, model):
        return [block.mlp.c_fc.out_features for block in model.transformer.h]

    def test_settings_build_the_shapes_they_name(self):
        dense = build_model(self.config(num_experts_per_layer=None, hidden_size=32))
        self.assertEqual(dense.config.hidden_size, 32)
        self.assertEqual(self.mlp_widths(dense), [128, 128])                    # 4 x hidden by default
        wide = build_model(self.config(num_experts_per_layer=None, hidden_size=32, mlp_width=320))
        self.assertEqual(self.mlp_widths(wide), [320, 320])
        moe = build_model(self.config(hidden_size=32, expert_width=40))
        for mixture in (m for m in moe.modules() if isinstance(m, Mixture)):
            self.assertEqual(mixture.experts[0].network[0].in_features, 32)
            self.assertEqual(mixture.experts[0].network[0].out_features, 40)
        default = build_model(self.config(hidden_size=32))
        mixture = next(m for m in default.modules() if isinstance(m, Mixture))
        self.assertEqual(mixture.experts[0].network[0].out_features, 64)       # 2 x hidden by default

    def test_matched_models_match(self):
        """Dense-small has the MoE's active size, dense-large its total size (up to the router)."""
        h, experts = 32, 4
        moe = parameter_counts(build_model(self.config(hidden_size=h, num_experts_per_layer=[experts] * 2, top_k=2)))
        small = parameter_counts(build_model(self.config(hidden_size=h, num_experts_per_layer=None)))
        large = parameter_counts(build_model(self.config(hidden_size=h, num_experts_per_layer=None,
                                                         mlp_width=experts * 2 * h)))
        router = 2 * (h * experts + experts)                                     # gate weights + biases, 2 layers
        biases = 2 * (experts - 1) * h                                           # each expert has its own output bias
        self.assertEqual(moe["non_embedding"] - large["non_embedding"], router + biases)
        # Two experts of width 2h do the dense 4h feed-forward's work, plus the router and one extra bias.
        self.assertEqual(moe["non_embedding_active"] - small["non_embedding_active"], router + 2 * h)

    def test_validation(self):
        moe = dict(tokenized_path=".", num_experts_per_layer=[4] * 8)
        for bad in (dict(pretrained=True, hidden_size=128),                   # checkpoint has its own shape
                    dict(pretrained=True, mlp_width=512),
                    dict(**moe, mlp_width=512),                                # MoE replaces the dense MLP
                    dict(tokenized_path=".", expert_width=64),                 # dense has no experts
                    dict(**moe, expert_width=0), dict(**moe, hidden_size=64.0)):
            with self.assertRaises(ValueError, msg=bad):
                RunConfig(**bad)
        RunConfig(**moe, pretrained=True, expert_width=64)                    # fresh experts can be any width
        with self.assertRaises(ValueError):                                     # 31 is not divisible by 2 heads
            build_model(self.config(hidden_size=31))

    def test_run_names(self):
        base = dict(tokenized_path=".")
        names = {RunConfig(**base, **change).run_name() for change in (
            {}, {"hidden_size": 128}, {"hidden_size": 128, "mlp_width": 2048},
            {"num_experts_per_layer": [8] * 8}, {"num_experts_per_layer": [8] * 8, "expert_width": 64})}
        self.assertEqual(len(names), 5)
        self.assertEqual(RunConfig(**base, hidden_size=128, mlp_width=2048).run_name(), "dense_lr0.001_d128_mlp2048_s0")
        RunConfig.load("configs/pretrained/dense.json")                         # old configs still load


class Items(unittest.TestCase):
    def test_deterministic_balanced_and_clean(self):
        items = probes.build_items()
        self.assertEqual(items, probes.build_items())
        counts = Counter(item["category"] for item in items)
        self.assertEqual(set(counts), set(probes.CATEGORIES))
        self.assertTrue(all(count <= probes.MAX_PER_CATEGORY for count in counts.values()))
        # Mirrored: every ending is right exactly as often as it is wrong, in every category.
        self.assertEqual({category: imbalance for category, imbalance in probes.balance(items).items() if imbalance}, {})
        self.assertEqual(len({(i["prompt"], i["right"], i["wrong"]) for i in items}), len(items))
        for item in items:
            self.assertTrue(item["right"].startswith(" ") and item["wrong"].startswith(" "), item)
            self.assertNotEqual(item["right"], item["wrong"])


class Scoring(Tiny):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0)
        self.model = build_model(self.config()).eval()

    def manual(self, prompt, continuation):
        ids = torch.tensor([prompt + continuation])
        logprobs = F.log_softmax(self.model(input_ids=ids).logits[0].float(), dim=-1)
        return sum(float(logprobs[len(prompt) - 1 + j, token]) for j, token in enumerate(continuation))

    def test_logprobs_match_and_ignore_batching(self):
        rows = [([1, 2, 3], [4]), ([5] * 9, [6, 7, 8]), ([9], [10, 11]), ([12, 13], [14, 15, 16, 17])]
        batched = probes.continuation_logprobs(self.model, rows, EOS, "cpu", batch_size=4)
        single = probes.continuation_logprobs(self.model, rows, EOS, "cpu", batch_size=1)
        for got, alone, (prompt, cont) in zip(batched, single, rows):
            self.assertAlmostEqual(got, self.manual(prompt, cont), places=4)
            self.assertAlmostEqual(got, alone, places=4)

    def test_score_and_summarize(self):
        items = [item for item in probes.build_items() if item["category"] in ("cause", "agreement")][:12]
        scored = probes.score_items(self.model, CharTokenizer(), items, "cpu")
        for row in scored:
            self.assertAlmostEqual(row["margin"], row["logp_right"] - row["logp_wrong"])
            self.assertEqual(row["correct"], row["margin"] > 0)
        summary = probes.summarize(scored)
        self.assertEqual(set(summary["groups"]), {"reasoning"})
        total = sum(c["n"] for c in summary["categories"].values())
        self.assertEqual(total, len(items))

    def test_loss_by_position_adds_up_to_the_test_loss(self):
        cfg = self.config()
        _, _, test_loader = loaders_for(cfg, TOKENIZER)
        buckets = probes.loss_by_position(self.model, test_loader, "cpu", bucket=16)
        tokens = sum(b["tokens"] for b in buckets)
        mean = sum(b["loss"] * b["tokens"] for b in buckets) / tokens
        overall = score(self.model, test_loader, "cpu")
        self.assertEqual(tokens, overall["tokens"])
        self.assertAlmostEqual(mean, overall["loss"], places=4)
        starts = [b["start"] for b in buckets]
        self.assertEqual(starts, sorted(starts))
        self.assertTrue(all(start % 16 == 0 for start in starts))


if __name__ == "__main__":
    unittest.main()
