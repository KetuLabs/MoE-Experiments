"""The guarantees comparisons rest on: same seed -> same run, resuming changes nothing, padding
changes nothing, scoring doesn't depend on batching, local corpora are split as promised.
CPU only, offline: python -m unittest tests.test_runner
"""

import csv
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from datasets import load_from_disk

from moe import dataset
from moe.analyze import expert_weights
from moe.collect import summarize, table
from moe.config import RunConfig
from moe.dataset import (META_FILE, PadCollator, check_tokenized, EpochShuffle, loaders_for, tokenize_and_save,
                         tokenized_meta)
from moe.losses import RouterRecorder, load_balance_loss, router_z_loss
from moe.model import Mixture, Router, count_parameters, parameter_counts, replace_mlps
from moe.models import build_model, load_run
from moe.routing import record_routing
from moe.runner import lm_loss, lm_loss_sum, lr_multiplier, score, set_seed, train
from tests._tiny import EOS, TOKENIZER, run_config, write_tokenized

TIMING = {"time_s", "tokens_per_s"}


def state(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def assert_same_state(test, a, b):
    test.assertEqual(a.keys(), b.keys())
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0, msg=name)


def comparable(history):
    return [{key: value for key, value in row.items() if key not in TIMING} for row in history]


class TinyRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        write_tokenized(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, **overrides):
        return run_config(self.dir, **overrides)

    def fit(self, cfg, run_dir=None, resume=False, stop_after_epochs=None):
        set_seed(cfg.seed)
        train_loader, valid_loader, _ = loaders_for(cfg, TOKENIZER)
        model = build_model(cfg)
        history = train(model, train_loader, valid_loader, "cpu", cfg, run_dir=run_dir, resume=resume,
                        stop_after_epochs=stop_after_epochs)
        return model, history

    def batch(self, lengths=(5, 40, 17)):
        rows = [{"input_ids": list(range(1, n)) + [EOS]} for n in lengths]
        return PadCollator(EOS)(rows)


class Reproducibility(TinyRun):
    def test_same_seed_same_run(self):
        model_a, history_a = self.fit(self.config())
        model_b, history_b = self.fit(self.config())
        self.assertEqual(comparable(history_a), comparable(history_b))
        assert_same_state(self, state(model_a), state(model_b))

    def test_initialization_depends_only_on_config(self):
        cfg = self.config()
        torch.manual_seed(123)  # whatever the caller did with the global generator before
        a = state(build_model(cfg))
        torch.manual_seed(456)
        b = state(build_model(cfg))
        assert_same_state(self, a, b)

    def test_different_seed_different_run(self):
        _, history_a = self.fit(self.config(seed=0))
        _, history_b = self.fit(self.config(seed=1))
        self.assertNotEqual(history_a[-1]["valid_loss"], history_b[-1]["valid_loss"])

    def test_resume_matches_uninterrupted(self):
        cfg = self.config()
        whole, history_whole = self.fit(cfg, run_dir=os.path.join(self.dir, "whole"))
        split_dir = os.path.join(self.dir, "split")
        self.fit(cfg, run_dir=split_dir, stop_after_epochs=1)
        resumed, history_resumed = self.fit(cfg, run_dir=split_dir, resume=True)
        self.assertEqual(comparable(history_whole), comparable(history_resumed))
        assert_same_state(self, state(whole), state(resumed))
        with open(os.path.join(split_dir, "provenance.json")) as f:
            self.assertEqual([entry["start_epoch"] for entry in json.load(f)], [0, 1])

    def test_resume_refuses_changed_settings(self):
        run_dir = os.path.join(self.dir, "run")
        self.fit(self.config(), run_dir=run_dir, stop_after_epochs=1)
        with self.assertRaisesRegex(ValueError, "lr"):
            self.fit(self.config(lr=1e-2), run_dir=run_dir, resume=True)

    def test_data_order_ignores_model(self):
        cfg = self.config()
        set_seed(0)
        loader, _, _ = loaders_for(cfg, TOKENIZER)
        first = [batch["input_ids"] for batch in loader]
        torch.rand(1000)  # e.g. a bigger model drawing more random numbers at initialization
        second = [batch["input_ids"] for batch in loader]
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)

    def test_epoch_shuffle(self):
        def order(seed, epoch):
            sampler = EpochShuffle(50, seed)
            sampler.set_epoch(epoch)
            return list(sampler)

        self.assertEqual(order(0, 1), order(0, 1))
        self.assertNotEqual(order(0, 0), order(0, 1))
        self.assertNotEqual(order(0, 1), order(1, 0))


class Data(TinyRun):
    def test_collator_scores_eos_and_masks_padding(self):
        batch = self.batch((3, 70))
        self.assertEqual(batch["input_ids"].shape, (2, 128))
        self.assertEqual(batch["labels"][0, 2].item(), EOS)            # the story's own EOS is scored
        self.assertTrue((batch["labels"][0, 3:] == -100).all())        # padding (also EOS) is not
        torch.testing.assert_close(batch["labels"] != -100, batch["attention_mask"].bool())

    def test_stale_cache_refused(self):
        path = os.path.join(self.dir, "tokenized")
        check_tokenized(path, tokenized_meta("tiny", "tiny-tokenizer", 70))
        with self.assertRaisesRegex(ValueError, "max_length"):
            check_tokenized(path, tokenized_meta("tiny", "tiny-tokenizer", 256))
        os.remove(os.path.join(path, "moe_tokenized.json"))
        with self.assertRaisesRegex(ValueError, "older code"):
            check_tokenized(path, tokenized_meta("tiny", "tiny-tokenizer", 70))


class Losses(TinyRun):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0)
        self.model = build_model(self.config()).eval()
        self.recorder = RouterRecorder(self.model)

    def router_outputs(self, batch):
        with torch.no_grad():
            self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        outputs = self.recorder.outputs
        self.recorder.clear()
        return outputs

    def test_router_losses_ignore_padding(self):
        lengths = (5, 40, 17)
        padded = self.router_outputs(self.batch(lengths))
        mask = self.batch(lengths)["attention_mask"]
        # The same stories one at a time, without padding: concatenate their real tokens.
        alone = [self.router_outputs(self.batch((n,))) for n in lengths]
        for layer, (logits, choices) in enumerate(padded):
            real_logits = torch.cat([row[layer][0][0, :n] for row, n in zip(alone, lengths)])
            real_choices = torch.cat([row[layer][1][0, :n] for row, n in zip(alone, lengths)])
            ones = torch.ones(len(real_logits))
            torch.testing.assert_close(load_balance_loss(logits, choices, mask),
                                       load_balance_loss(real_logits, real_choices, ones))
            torch.testing.assert_close(router_z_loss(logits, mask), router_z_loss(real_logits, ones))

    def test_balance_matches_packed_formula(self):
        logits, choices = self.router_outputs(self.batch((64, 64)))[0]
        experts = logits.shape[-1]
        shares = (choices.reshape(-1, 1) == torch.arange(experts)).float().mean(0)
        expected = experts * (shares * logits.softmax(-1).mean((0, 1))).sum()  # packed_train._track_balance
        torch.testing.assert_close(load_balance_loss(logits, choices, torch.ones(choices.shape[:2])), expected)

    def test_even_routing_gives_one(self):
        logits = torch.zeros(8, 4)
        choices = torch.tensor([[0, 1], [2, 3]] * 4)
        self.assertAlmostEqual(load_balance_loss(logits, choices, torch.ones(8)).item(), 1.0, places=6)

    def test_router_is_float32_under_autocast(self):
        router = Router(16, 4, 2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, weights, _ = router(torch.randn(3, 16))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertEqual(weights.dtype, torch.float32)

    def test_lm_loss_matches_hugging_face(self):
        batch = self.batch()
        with torch.no_grad():
            expected = self.model(**batch).loss
            torch.testing.assert_close(lm_loss(self.model, batch), expected)
            total, tokens = lm_loss_sum(self.model, batch)
            torch.testing.assert_close(total / tokens, expected)

    def test_score_uses_pytorch_experts(self):
        mixtures = [module for module in self.model.modules() if isinstance(module, Mixture)]
        seen = []
        hooks = [module.register_forward_pre_hook(lambda module, _: seen.append(module.use_triton))
                 for module in mixtures]
        for module in mixtures:
            module.use_triton = True  # as after training with triton_experts
        _, valid_loader, _ = loaders_for(self.config(), TOKENIZER)
        score(self.model, valid_loader, "cpu")
        for hook in hooks:
            hook.remove()
        self.assertTrue(seen)
        self.assertFalse(any(seen))
        self.assertTrue(all(module.use_triton for module in mixtures))  # restored for further training

    def test_score_ignores_batching(self):
        scores = []
        for batch_size in (1, 7):
            cfg = self.config(batch_size=batch_size)
            _, valid_loader, _ = loaders_for(cfg, TOKENIZER)
            scores.append(score(self.model, valid_loader, "cpu"))
        self.assertAlmostEqual(scores[0]["loss"], scores[1]["loss"], places=5)
        self.assertEqual(scores[0]["tokens"], scores[1]["tokens"])
        self.assertEqual(scores[0]["shares"], scores[1]["shares"])


class Training(TinyRun):
    def test_experts_only_freezes_the_rest(self):
        cfg = self.config(train_full_model=False)
        model, _ = self.fit(cfg)
        torch.manual_seed(cfg.seed)
        initial = state(build_model(cfg))
        for name, tensor in state(model).items():
            changed = not torch.equal(tensor, initial[name])
            self.assertEqual(changed, ".mlp." in name, name)

    def test_freeze_backbone_epochs(self):
        cfg = self.config(freeze_backbone_epochs=1)
        initial = state(build_model(cfg))
        run_dir = os.path.join(self.dir, "run")
        after_one, _ = self.fit(cfg, run_dir=run_dir, stop_after_epochs=1)
        self.assertTrue(torch.equal(state(after_one)["transformer.wte.weight"], initial["transformer.wte.weight"]))
        after_two, _ = self.fit(cfg, run_dir=run_dir, resume=True)
        self.assertFalse(torch.equal(state(after_two)["transformer.wte.weight"], initial["transformer.wte.weight"]))

    def test_two_stage_schedule(self):
        cfg = self.config(epochs=3, freeze_backbone_epochs=1, lr=1e-2, unfrozen_lr=1e-3, warmup_fraction=0.25)
        steps = 6  # per epoch: 48 stories / batch 8
        lr = [cfg.lr * lr_multiplier(step, cfg, steps) for step in range(3 * steps)]
        self.assertAlmostEqual(max(lr[:steps]), 1e-2)                  # frozen stage peaks at lr
        self.assertAlmostEqual(lr[steps], 1e-3 / 3)                    # unfrozen stage warms up again...
        self.assertAlmostEqual(max(lr[steps:]), 1e-3)                  # ...to unfrozen_lr
        self.assertLess(lr[steps - 1], 1e-2 / 2)                       # each stage decays before the next
        self.assertEqual(lr, [cfg.lr * lr_multiplier(step, cfg, steps) for step in range(3 * steps)])

    def test_two_stage_resume_matches_uninterrupted(self):
        cfg = self.config(epochs=3, freeze_backbone_epochs=1, unfrozen_lr=1e-3)
        whole, history_whole = self.fit(cfg, run_dir=os.path.join(self.dir, "whole"))
        split_dir = os.path.join(self.dir, "split")
        self.fit(cfg, run_dir=split_dir, stop_after_epochs=1)    # stop right at the unfreeze
        resumed, history_resumed = self.fit(cfg, run_dir=split_dir, resume=True)
        self.assertEqual(comparable(history_whole), comparable(history_resumed))
        assert_same_state(self, state(whole), state(resumed))

    def test_logs_router_health(self):
        _, history = self.fit(self.config(epochs=1))
        row = history[-1]
        self.assertGreaterEqual(row["balance_loss"], 1.0 - 1e-6)
        self.assertTrue(0 < row["load_entropy"] <= 1)
        self.assertEqual(row["steps"], 6)  # 48 stories / batch 8
        self.assertGreater(row["tokens_seen"], 0)

    def test_dense_run(self):
        _, history = self.fit(self.config(num_experts_per_layer=None, epochs=1))
        self.assertIsNone(history[-1]["balance_loss"])

    def test_step_logging_preserves_training_and_resume(self):
        cfg_off = self.config(eval_every=None)
        model_off, history_off = self.fit(cfg_off, run_dir=os.path.join(self.dir, "off"))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "off", "steps.csv")))

        whole_dir = os.path.join(self.dir, "whole")
        cfg_on = self.config(eval_every=4)
        model_on, history_on = self.fit(cfg_on, run_dir=whole_dir)
        self.assertEqual(comparable(history_off), comparable(history_on))
        assert_same_state(self, state(model_off), state(model_on))

        with open(os.path.join(whole_dir, "steps.csv")) as f:
            whole_steps = list(csv.DictReader(f))
        self.assertEqual([int(row["step"]) for row in whole_steps], [0, 4, 8, 12])
        self.assertEqual(whole_steps[0]["train_loss"], "")
        self.assertTrue(all(row["train_loss"] and row["valid_loss"] for row in whole_steps[1:]))
        self.assertAlmostEqual(float(whole_steps[-1]["valid_loss"]), history_on[-1]["valid_loss"], places=6)
        for row in whole_steps:
            shares = json.loads(row["expert_shares"])
            self.assertEqual([len(layer) for layer in shares], cfg_on.num_experts_per_layer)
            for layer in shares:
                self.assertAlmostEqual(sum(layer), 1.0, places=5)
            expected_min = min(min(layer) * len(layer) for layer in shares)
            self.assertAlmostEqual(float(row["min_expert_share"]), expected_min, places=6)

        split_dir = os.path.join(self.dir, "split")
        self.fit(cfg_on, run_dir=split_dir, stop_after_epochs=1)
        resumed, _ = self.fit(cfg_on, run_dir=split_dir, resume=True)
        assert_same_state(self, state(model_on), state(resumed))
        with open(os.path.join(split_dir, "steps.csv")) as f:
            self.assertEqual(list(csv.DictReader(f)), whole_steps)

    def test_load_run_round_trip(self):
        cfg = self.config(epochs=1)
        run_dir = cfg.run_dir()
        model, _ = self.fit(cfg, run_dir=run_dir)
        loaded, loaded_cfg = self.load(run_dir)
        self.assertEqual(loaded_cfg, cfg)
        batch = self.batch()
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(loaded(**batch).logits, model(**batch).logits)

    def load(self, run_dir):
        with mock.patch("moe.dataset.get_tokenizer", return_value=TOKENIZER):
            model, _, cfg = load_run(run_dir, checkpoint="last")
        return model, cfg


class Accounting(unittest.TestCase):
    def test_parameter_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            write_tokenized(directory, sizes=(1, 1, 1))
            dense = build_model(run_config(directory, num_experts_per_layer=None))
            moe = build_model(run_config(directory))
        dense_counts = parameter_counts(dense)
        self.assertEqual(dense_counts["active"], dense_counts["total"])
        embeddings = count_parameters(dense.transformer.wte) + count_parameters(dense.transformer.wpe)
        self.assertEqual(dense_counts["non_embedding"], dense_counts["total"] - embeddings)
        counts = parameter_counts(moe)
        first, second = [module for module in moe.modules() if isinstance(module, Mixture)]
        self.assertEqual(counts["total"] - counts["active"], count_parameters(first.experts) // 2)  # 2 of 4 idle
        self.assertEqual(second.num_experts, second.router.k)                                       # all active

    def test_collect_averages_seeds(self):
        runs = [(f"run{seed}", {"seed": seed, "lr": 0.001, "name": None}, {"best_valid_loss": loss, "test_loss": loss})
                for seed, loss in ((0, 2.0), (1, 2.2))]
        varying, rows = table(runs)
        self.assertEqual(varying, ["seed"])
        summary, = summarize(varying, rows)
        self.assertEqual(summary["seeds"], 2)
        self.assertAlmostEqual(summary["best_valid_loss_mean"], 2.1)

    def test_run_names_tell_sweeps_apart(self):
        base = dict(tokenized_path=".", num_experts_per_layer=[4] * 8)
        self.assertEqual(RunConfig(**base).run_name(), "moe_4-4-4-4-4-4-4-4_k2_lr0.001_s0")
        names = {RunConfig(**base, **change).run_name() for change in (
            {}, {"load_balance_alpha": 0.0}, {"router_z_alpha": 1e-3}, {"train_full_model": False},
            {"freeze_backbone_epochs": 1}, {"lr_schedule": "constant"}, {"batch_size": 64}, {"seed": 1})}
        self.assertEqual(len(names), 8)
        self.assertEqual(RunConfig(**base, name="mine").run_name(), "mine")

    def test_config_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = RunConfig(tokenized_path=directory, num_experts_per_layer=[4] * 8)
            cfg.save(os.path.join(directory, "c.json"))
            self.assertEqual(RunConfig.load(os.path.join(directory, "c.json")), cfg)
        with self.assertRaises(ValueError):
            RunConfig(num_experts_per_layer=None, train_full_model=False)
        with self.assertRaises(ValueError):
            RunConfig(lr_schedule="linear")
        moe = dict(num_experts_per_layer=[4] * 8)
        for bad in ({"unfrozen_lr": 1e-4},                                     # nothing to unfreeze
                    {"freeze_backbone_epochs": 5, "epochs": 5},                # never unfreezes
                    {"freeze_backbone_epochs": 1, "train_full_model": False}):  # contradictory
            with self.assertRaises(ValueError, msg=bad):
                RunConfig(**moe, **bad)
        RunConfig(**moe, freeze_backbone_epochs=1, unfrozen_lr=1e-4)
        RunConfig.load("configs/varying_experts_lb/wave_l45_s0.json")


class ExpertPartition(TinyRun):
    """replace_mlps splits each block's dense MLP evenly over that block's experts."""

    def dense(self):
        return build_model(self.config(num_experts_per_layer=None))

    @staticmethod
    def weights(module):
        return sum(param.numel() for name, param in module.named_parameters() if name.endswith("weight"))

    def test_experts_partition_the_dense_mlp(self):
        dense = self.dense()
        dense_mlps = [block.mlp for block in dense.transformer.h]
        dense_width = dense_mlps[0].c_fc.out_features  # 64 in the tiny model
        model = replace_mlps(self.dense(), [4, 2], k=2)
        for mixture, dense_mlp, experts in zip([block.mlp for block in model.transformer.h], dense_mlps, [4, 2]):
            self.assertEqual([expert.network[0].out_features for expert in mixture.experts],
                             [dense_width // experts] * experts)
            # Same weights as the dense MLP; only the per-expert output biases are extra.
            self.assertEqual(self.weights(mixture.experts), self.weights(dense_mlp))

    def test_uneven_split_fails(self):
        with self.assertRaisesRegex(AssertionError, "does not split evenly into 3 experts"):
            replace_mlps(self.dense(), [3, 2], k=2)

    def test_explicit_hidden_dim_is_used_as_is(self):
        model = replace_mlps(self.dense(), [3, 2], k=2, hidden_dim=10)  # no divisibility or size check
        self.assertEqual({expert.network[0].out_features for block in model.transformer.h
                          for expert in block.mlp.experts}, {10})

    def test_weight_check_catches_a_bad_partition(self):
        class TooWide(Mixture):
            def __init__(self, input_dim, output_dim, num_experts=4, k=2, hidden_dim=None):
                super().__init__(input_dim, output_dim, num_experts, k, hidden_dim + 1)

        with mock.patch("moe.model.Mixture", TooWide):
            with self.assertRaisesRegex(AssertionError, "weights"):
                replace_mlps(self.dense(), [4, 2], k=2)

    def test_scale_by_top_k_multiplies_the_output_by_k(self):
        plain = replace_mlps(self.dense(), [4, 2], k=[2, 1]).eval()
        scaled = replace_mlps(self.dense(), [4, 2], k=[2, 1], scale_by_top_k=True).eval()
        scaled.load_state_dict(plain.state_dict())
        x = torch.randn(3, 5, plain.config.hidden_size)
        for k, a, b in zip([2, 1], plain.transformer.h, scaled.transformer.h):
            with torch.no_grad():
                torch.testing.assert_close(b.mlp(x), a.mlp(x) * k)
                torch.testing.assert_close(b.mlp.forward_dense(x), b.mlp(x))
        cfg = self.config(scale_by_top_k=True)
        self.assertIn("_sk", cfg.run_name())
        self.assertEqual([block.mlp.output_scale for block in build_model(cfg).transformer.h], [2.0, 2.0])
        with self.assertRaises(ValueError):
            self.config(num_experts_per_layer=None, scale_by_top_k=True)

    def test_reinit_mlp_keeps_everything_but_the_feed_forward(self):
        def pretrained(_name):
            torch.manual_seed(123)
            return build_model(self.config(num_experts_per_layer=None, pretrained=False))

        with mock.patch("moe.models.load_model", side_effect=pretrained):
            original = build_model(self.config(num_experts_per_layer=None, pretrained=True)).state_dict()
            cfg = self.config(num_experts_per_layer=None, pretrained=True, reinit_mlp=True)
            reinit = build_model(cfg).state_dict()
        self.assertIn("_rmlp", cfg.run_name())
        for name, value in original.items():
            same = torch.equal(value, reinit[name])
            if ".mlp." in name and not name.endswith("bias"):
                self.assertFalse(same, name)
            elif ".mlp." not in name:
                self.assertTrue(same, name)
        for bad in (dict(pretrained=False), dict(pretrained=True, num_experts_per_layer=[4, 2])):
            with self.assertRaises(ValueError, msg=bad):
                self.config(**{"num_experts_per_layer": None, **bad, "reinit_mlp": True})


class PerLayerTopK(TinyRun):
    EXPERTS, TOP_K = [4, 4], [3, 1]

    def config(self, **overrides):
        return super().config(**{"num_experts_per_layer": self.EXPERTS, "top_k": self.TOP_K, **overrides})

    def test_validation_and_names(self):
        base = dict(tokenized_path=".", num_experts_per_layer=[4, 2, 8])
        self.assertEqual(RunConfig(**base, top_k=[2, 1, 4]).run_name(), "moe_4-2-8_k2-1-4_lr0.001_s0")
        # Equal entries are the same model as the plain number: same config, same run folder.
        self.assertEqual(RunConfig(**base, top_k=[2, 2, 2]), RunConfig(**base, top_k=2))
        for bad in ([2, 1], [2, 1, 4, 1], [2, 3, 4], [2, 0, 4], [], 3, 0):
            with self.assertRaises(ValueError, msg=bad):
                RunConfig(**base, top_k=bad)
        with self.assertRaises(ValueError):
            RunConfig(tokenized_path=".", top_k=[2, 1, 4])  # dense

    def test_each_layer_uses_its_own_k(self):
        model = build_model(self.config()).eval()
        recorder = RouterRecorder(model)
        batch = self.batch()
        with torch.no_grad():
            model(**batch)
        self.assertEqual([choices.shape[-1] for _, choices in recorder.outputs], self.TOP_K)
        first, second = [module for module in model.modules() if isinstance(module, Mixture)]
        counts = parameter_counts(model)
        self.assertEqual(counts["total"] - counts["active"],  # 1 of 4 idle, then 3 of 4 idle
                         count_parameters(first.experts) // 4 + count_parameters(second.experts) * 3 // 4)

    def test_wrong_number_of_layers(self):
        with self.assertRaises(AssertionError):
            replace_mlps(build_model(self.config(num_experts_per_layer=None, top_k=2)), self.EXPERTS, k=[2])

    def test_train_save_and_load(self):
        cfg = self.config(epochs=1)
        model, history = self.fit(cfg, run_dir=cfg.run_dir())
        self.assertGreaterEqual(history[-1]["balance_loss"], 1.0 - 1e-6)
        with mock.patch("moe.dataset.get_tokenizer", return_value=TOKENIZER):
            loaded, _, loaded_cfg = load_run(cfg.run_dir(), checkpoint="last")
        self.assertEqual(loaded_cfg, cfg)
        batch = self.batch()
        with torch.no_grad():
            torch.testing.assert_close(loaded(**batch).logits, model.eval()(**batch).logits)

    def test_routing_analysis(self):
        model = build_model(self.config())
        batch = self.batch()
        encoded = SimpleNamespace(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        with mock.patch("moe.routing.encode", return_value=encoded):
            routing = record_routing(model, TOKENIZER, ["doc"] * len(batch["input_ids"]))
        self.assertEqual(routing["experts"].shape[1:], (2, 3))
        self.assertTrue((routing["experts"][:, 0] >= 0).all())
        self.assertTrue((routing["experts"][:, 1, 1:] == -1).all())  # unused slots of the k=1 layer
        for layer, k in enumerate(self.TOP_K):
            weights = expert_weights(routing, layer)
            self.assertEqual(weights.shape[1], 4)
            self.assertTrue(((weights > 0).sum(1) == k).all())
            np.testing.assert_allclose(weights.sum(1), 1, atol=1e-5)


# The local-corpus path of moe.dataset ("local:<name>"): tiny corpora and a character tokenizer.

CHAR_EOS = 95
CHAR_MAX_LENGTH = 16


class CharTokenizer:
    """One token per character (code point mod 95), like a fast tokenizer's batch call."""
    eos_token_id = CHAR_EOS
    name_or_path = "char"

    def __call__(self, texts):
        return {"input_ids": [[ord(c) % 95 for c in text] for text in texts]}


def write_corpus(directory, name, docs):
    with open(os.path.join(directory, f"{name}.txt"), "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(f"{doc}\n<|endoftext|>\n")


def corpus(tag, count, length):
    """`count` distinct documents of `length` characters, e.g. "a0000....". Every doc is unique."""
    return [f"{tag}{i:04d}".ljust(length, ".") for i in range(count)]


def rows_to_docs(rows):
    """Join consecutive rows back into documents (each ends with CHAR_EOS)."""
    docs, current = [], []
    for row in rows:
        current += row
        if row[-1] == CHAR_EOS:
            docs.append(tuple(current))
            current = []
    return docs


def encode(doc):
    return tuple(CharTokenizer()([doc])["input_ids"][0] + [CHAR_EOS])


class LocalCorpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = self.tmp.name
        self.patches = [mock.patch("moe.data.DATA_DIR", Path(self.data_dir)), mock.patch("moe.data.HELD_OUT", 6)]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.tmp.cleanup()

    def build(self, name, budget):
        path = os.path.join(self.data_dir, ".tokenized", name)
        with mock.patch("moe.dataset.TOKENS_PER_EPOCH", budget):
            tokenize_and_save(f"local:{name}", CharTokenizer(), CHAR_MAX_LENGTH, path)
            expected = tokenized_meta(f"local:{name}", "char", CHAR_MAX_LENGTH)
            check_tokenized(path, expected)
        with open(os.path.join(path, META_FILE)) as f:
            meta = json.load(f)
        splits = load_from_disk(path)
        return {split: [list(row) for row in splits[split]["input_ids"]] for split in splits}, meta

    def test_documents_are_split_not_truncated_and_held_out_never_trained(self):
        docs = corpus("w", 40, 50)  # 51 tokens with CHAR_EOS -> rows of 16, 16, 16, 3
        write_corpus(self.data_dir, "wiki", docs)
        splits, meta = self.build("wiki", budget=10_000)  # More than the corpus: everything is used.

        for rows in splits.values():
            self.assertTrue(all(1 <= len(row) <= CHAR_MAX_LENGTH for row in rows))
        self.assertEqual([len(row) for row in splits["train"][:4]], [16, 16, 16, 3])
        trained = rows_to_docs(splits["train"])
        held = rows_to_docs(splits["valid"]) + rows_to_docs(splits["test"])
        self.assertEqual(sorted(trained), sorted(encode(doc) for doc in docs[6:]))   # Whole, once each.
        self.assertEqual(sorted(held), sorted(encode(doc) for doc in docs[:6]))      # The first HELD_OUT.
        self.assertEqual(len(rows_to_docs(splits["valid"])), 3)
        self.assertEqual(meta["tokens"]["train"], 34 * 51)

    def test_budget_takes_a_random_subset_of_a_large_corpus(self):
        docs = corpus("p", 200, 50)
        write_corpus(self.data_dir, "code", docs)
        splits, meta = self.build("code", budget=1_000)

        tokens = sum(len(row) for row in splits["train"])
        self.assertGreaterEqual(tokens, 1_000)
        self.assertLess(tokens, 1_000 + CHAR_MAX_LENGTH)
        trained = rows_to_docs(splits["train"])
        self.assertTrue(set(trained) <= {encode(doc) for doc in docs[6:]})
        self.assertNotEqual(trained[:5], [encode(doc) for doc in docs[6:11]])  # Shuffled, not the file's head.
        self.assertEqual(meta["sources"]["code"]["train_tokens"], tokens)

    def test_mixed_gives_every_corpus_the_same_tokens_repeating_small_ones(self):
        sizes = {"TinyStories-train": 300, "simple_wiki": 300, "python": 300, "gsm8k": 12, "gujarati_wiki": 300}
        for index, (name, count) in enumerate(sizes.items()):
            write_corpus(self.data_dir, name, corpus("abcde"[index], count, 30))
        write_corpus(self.data_dir, "TinyStories-valid", corpus("v", 20, 30))
        splits, meta = self.build("mixed", budget=5 * 620)

        for name, source in meta["sources"].items():
            self.assertGreaterEqual(source["train_tokens"], 620, name)
            self.assertLess(source["train_tokens"], 620 + CHAR_MAX_LENGTH, name)
        counts = Counter(rows_to_docs(splits["train"]))
        small = [doc for doc in counts if doc[0] == ord("d") % 95]
        self.assertEqual(len(small), 6)                    # Every GSM8K training document...
        self.assertGreater(max(counts[doc] for doc in small), 1)  # ...repeated to fill its share.
        self.assertEqual(meta["sources"]["TinyStories"]["valid_rows"] + meta["sources"]["TinyStories"]["test_rows"],
                         6 * 2)  # The first HELD_OUT of TinyStories-valid, 31 tokens = 2 rows each.

    def test_config_points_local_runs_at_their_own_cache(self):
        cfg = RunConfig(dataset_name="local:python", num_proc=1)
        self.assertEqual(cfg.tokenized_path, os.path.join("data", ".tokenized", "python_tok256"))
        self.assertEqual(tokenized_meta("local:python", "t", 256)["tokens_per_epoch"], dataset.TOKENS_PER_EPOCH)
        self.assertNotIn("tokens_per_epoch", tokenized_meta("roneneldan/TinyStories", "t", 256))


if __name__ == "__main__":
    unittest.main()
