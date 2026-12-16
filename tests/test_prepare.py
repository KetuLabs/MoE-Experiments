"""What moe.prepare asks for, and that the shipped multi-domain configs are consistent.

No torch, no network: python -m unittest tests.test_prepare
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from moe import data, prepare
from moe.config import RunConfig

CONFIG_FOLDERS = ("configs/multi_domain", "configs/multi_domain_dense", "configs/multi_domain_seeds")


class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data = self.tmp / "data"
        self.data.mkdir()
        patch = mock.patch.object(data, "DATA_DIR", self.data)
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, name, dataset, **settings):
        path = self.tmp / "configs" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        RunConfig(dataset_name=dataset, tokenized_path=str(self.tmp / "tok" / name), **settings).save(path)
        return path

    def test_corpora(self):
        self.assertEqual(prepare.corpora("local:mixed"), list(data.MIXED))
        self.assertEqual(prepare.corpora("local:python"), ["python"])
        self.assertEqual(prepare.corpora("roneneldan/TinyStories"), [])
        with self.assertRaises(ValueError):
            prepare.corpora("local:pyhton")

    def test_single_corpus_needs_its_file_and_a_cache(self):
        path = self.write("python", "local:python")
        self.assertEqual(prepare.plan([path]), (["python"], {str(self.tmp / "tok" / "python"): str(path)}))
        (self.data / "python.txt").write_text("x")
        self.assertEqual(prepare.plan([path])[0], [])

    def test_mixed_needs_every_corpus_once(self):
        (self.data / "python.txt").write_text("x")
        downloads, _ = prepare.plan([self.write("mixed", "local:mixed")])
        self.assertEqual(downloads, ["TinyStories-train", "TinyStories-valid", "simple_wiki", "gsm8k", "gujarati_wiki"])

    def test_dense_and_moe_on_one_corpus_share_a_cache(self):
        dense = self.write("dense", "local:gsm8k", pretrained=True)
        moe = self.write("moe", "local:gsm8k", pretrained=True, num_experts_per_layer=[8] * 8)
        cfg_a, cfg_b = RunConfig.load(dense), RunConfig.load(moe)
        cfg_b.tokenized_path = cfg_a.tokenized_path
        cfg_b.save(moe)
        downloads, tokenize = prepare.plan([dense, moe])
        self.assertEqual(downloads, ["gsm8k"])
        self.assertEqual(list(tokenize.values()), [str(dense)])

    def test_finished_cache_is_skipped(self):
        path = self.write("python", "local:python")
        (self.tmp / "tok" / "python").mkdir(parents=True)
        self.assertEqual(prepare.plan([path])[1], {})

    def test_folder_skips_symlinks(self):
        real = self.write("real", "local:python")
        (real.parent / "alias.json").symlink_to(real)
        self.assertEqual(prepare.config_files([real.parent]), [real])

    def test_default_cache_of_a_local_corpus_is_in_data(self):
        self.assertEqual(RunConfig(dataset_name="local:mixed").tokenized_path, "data/.tokenized/mixed_tok256")


class ShippedConfigsTest(unittest.TestCase):
    def setUp(self):
        self.configs = {path: RunConfig.load(path) for folder in CONFIG_FOLDERS
                        for path in prepare.config_files([folder])}

    def test_run_names_are_unique(self):
        names = [cfg.run_name() for cfg in self.configs.values()]
        self.assertEqual(len(names), len(set(names)))

    def test_every_config_trains_on_a_known_corpus(self):
        for path, cfg in self.configs.items():
            self.assertTrue(prepare.corpora(cfg.dataset_name), path)

    def test_dense_and_moe_differ_only_in_the_model(self):
        """Each dense config has an MoE twin (same corpus and seed) with identical data and training settings."""
        model_fields = {"name", "num_experts_per_layer", "top_k", "load_balance_alpha", "triton_experts",
                        "reinit_mlp"}
        by_key = {}
        for cfg in self.configs.values():
            if cfg.reinit_mlp:
                continue
            by_key.setdefault((cfg.dataset_name, cfg.seed), {})["moe" if cfg.num_experts_per_layer else "dense"] = cfg
        for key, pair in by_key.items():
            self.assertEqual(set(pair), {"dense", "moe"}, key)
            a, b = pair["dense"].__dict__, pair["moe"].__dict__
            self.assertEqual({k: v for k, v in a.items() if k not in model_fields},
                             {k: v for k, v in b.items() if k not in model_fields}, key)


if __name__ == "__main__":
    unittest.main()
