"""Small offline stand-ins for the model and the tokenized dataset, shared by the runner tests."""

import json
import os
import random
from types import SimpleNamespace

from datasets import Dataset, DatasetDict
from transformers import GPTNeoConfig

from moe.config import RunConfig
from moe.dataset import META_FILE, tokenized_meta

EOS = 95


def model_config(hidden=16, heads=2, layers=2, vocab=96, dropout=0.1):
    """A GPT-Neo config like TinyStories-1M's, shrunk. Dropout is on so resuming has to restore the RNG."""
    return GPTNeoConfig(
        vocab_size=vocab, max_position_embeddings=128, hidden_size=hidden, num_layers=layers, num_heads=heads,
        attention_types=[[["global", "local"], layers // 2]], window_size=64, intermediate_size=4 * hidden,
        embed_dropout=dropout, attention_dropout=dropout, resid_dropout=dropout,
        bos_token_id=EOS, eos_token_id=EOS,
    )


def write_model(directory, **options):
    path = os.path.join(directory, "model")
    model_config(**options).save_pretrained(path)
    return path


def write_tokenized(directory, sizes=(48, 20, 20), max_length=70, vocab=96, seed=0):
    """Random 'stories' (each ending with EOS) saved like moe.dataset.tokenize_and_save does."""
    rng = random.Random(seed)

    def split(size):
        rows = [[rng.randrange(vocab - 1) for _ in range(rng.randrange(2, max_length))] + [EOS] for _ in range(size)]
        return Dataset.from_dict({"input_ids": rows})

    path = os.path.join(directory, "tokenized")
    DatasetDict({name: split(size) for name, size in zip(("train", "valid", "test"), sizes)}).save_to_disk(path)
    with open(os.path.join(path, META_FILE), "w") as f:
        json.dump(tokenized_meta("tiny", "tiny-tokenizer", max_length), f)
    return path


def run_config(directory, model_options=None, **overrides):
    """A RunConfig over write_tokenized's data. model_options: model_config() arguments (first call only)."""
    settings = dict(
        model_name=write_model(directory, **(model_options or {})) if not os.path.exists(os.path.join(directory, "model"))
        else os.path.join(directory, "model"),
        tokenizer_name="tiny-tokenizer", dataset_name="tiny", max_length=70,
        tokenized_path=os.path.join(directory, "tokenized"), num_experts_per_layer=[4, 2], top_k=2,
        batch_size=8, epochs=2, lr=3e-3, log_every=0, runs_root=os.path.join(directory, "runs"), num_proc=1,
    )
    settings.update(overrides)
    return RunConfig(**settings)


TOKENIZER = SimpleNamespace(pad_token_id=EOS)
