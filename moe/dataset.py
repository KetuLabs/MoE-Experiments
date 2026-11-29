"""TinyStories from the Hugging Face hub, tokenized once to disk, served as padded batches.

Every story ends with EOS, and that EOS is a scored target, so the model learns where stories
end (as in moe/train.py and moe/routing.py). Padding uses the EOS id too, so padding is told
apart by `attention_mask`, never by the token id: labels are -100 wherever attention_mask is 0.
"""

import json
import os

import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from transformers import AutoTokenizer

from moe.config import available_cpus

SPLIT_SEED = 0   # Fixes the valid/test split and the validation subset, whatever a run's seed is.
FORMAT = 2       # Bump whenever tokenization changes, so stale caches are refused instead of reused.
META_FILE = "moe_tokenized.json"
PAD_MULTIPLE = 64


def get_tokenizer(tokenizer_name):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def tokenize_function(batch, tokenizer, max_length):
    """Each story + EOS, truncated to max_length. Only input_ids are stored; masks come from lengths."""
    texts = [text + tokenizer.eos_token for text in batch["text"]]
    return {"input_ids": tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]}


def tokenized_meta(dataset_name, tokenizer_name, max_length):
    """What a tokenized cache must have been built with to be used by a run."""
    return {"format": FORMAT, "dataset": dataset_name, "tokenizer": tokenizer_name,
            "max_length": max_length, "split_seed": SPLIT_SEED}


def tokenize_and_save(dataset_name, tokenizer, max_length, tokenized_path, num_proc=1):
    """Tokenize the whole dataset once and save train/valid/test to disk.
    - The validation split is halved into valid and test, always with SPLIT_SEED, so every run
      (any seed) is scored on the same stories.
    num_proc: processes for tokenization (match the CPUs the job has)
    """
    dataset = load_dataset(dataset_name)
    other_datasets = dataset["validation"].train_test_split(test_size=0.5, seed=SPLIT_SEED)

    splits = {
        "train": dataset["train"],
        "valid": other_datasets["train"],
        "test": other_datasets["test"],
    }
    fn_kwargs = {"tokenizer": tokenizer, "max_length": max_length}
    tokenized = {
        name: split.map(
            tokenize_function, batched=True, remove_columns=split.column_names, fn_kwargs=fn_kwargs,
            num_proc=num_proc,
        )
        for name, split in splits.items()
    }
    DatasetDict(tokenized).save_to_disk(tokenized_path)
    meta = tokenized_meta(dataset_name, tokenizer.name_or_path, max_length)
    meta["sizes"] = {name: len(split) for name, split in tokenized.items()}
    with open(os.path.join(tokenized_path, META_FILE), "w") as f:
        json.dump(meta, f, indent=2)


def check_tokenized(tokenized_path, expected):
    """Refuse a cache that was built differently (or by older code) from what the run expects."""
    path = os.path.join(tokenized_path, META_FILE)
    if not os.path.exists(path):
        raise ValueError(f"{tokenized_path} has no {META_FILE}: it was built by older code (no EOS). "
                         "Delete it and tokenize again (sbatch slurm/tokenize.sh).")
    with open(path) as f:
        meta = json.load(f)
    differences = [f"  {key}: cache {meta.get(key)!r}, run {value!r}"
                   for key, value in expected.items() if meta.get(key) != value]
    if differences:
        raise ValueError(f"{tokenized_path} was tokenized differently:\n" + "\n".join(differences))


def random_subset(dataset, size, seed):
    """A random sample of `size` examples (the same one for the same seed). None = everything.

    The row numbers are sorted, so the one-time copy (flatten_indices) reads the dataset front
    to back instead of jumping around. datasets caches that copy next to the tokenized data,
    so later runs with the same size and seed load it directly. The DataLoader shuffles anyway.
    """
    if size is None or size >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:size].sort().values
    return dataset.select(indices.tolist()).flatten_indices()


class PadCollator:
    """Right-pad a list of {"input_ids": [...]} to a multiple of `multiple` tokens.

    Padding to a multiple of 64 (64/128/192/256) means torch.compile only sees a few shapes.
    labels = input_ids with -100 on padding, so the real EOS that ends each story is scored.
    """

    def __init__(self, pad_id, multiple=PAD_MULTIPLE):
        self.pad_id = pad_id
        self.multiple = multiple

    def __call__(self, features):
        rows = [list(feature["input_ids"]) for feature in features]
        longest = max(len(row) for row in rows)
        length = -(-longest // self.multiple) * self.multiple
        input_ids = torch.full((len(rows), length), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), length), dtype=torch.long)
        for i, row in enumerate(rows):
            input_ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            attention_mask[i, :len(row)] = 1
        labels = input_ids.masked_fill(attention_mask == 0, -100)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class EpochShuffle(torch.utils.data.Sampler):
    """Shuffle with a generator seeded from (seed, epoch) alone.

    The order of batches then depends on nothing else: not on the model's initialization (so a
    dense model and an MoE with the same seed see the same batches), and not on whether the run
    was resumed (a resumed epoch is shuffled exactly like an uninterrupted one).
    """

    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        return iter(torch.randperm(self.size, generator=generator).tolist())

    def __len__(self):
        return self.size


def get_dataloaders(tokenizer, tokenized_path, batch_size=32, train_size=None, valid_size=None, seed=0,
                    expected=None):
    """Load the tokenized splits and wrap them in DataLoaders.
    - train_size takes a random training subset fixed by `seed`; valid_size a validation subset
      fixed by SPLIT_SEED (the same for every run). None = the whole split.
    - expected: tokenized_meta(...) the cache must match (see check_tokenized).
    """
    if expected is not None:
        check_tokenized(tokenized_path, expected)
    # Read the tokenized data (~2.3 GB) into RAM once, front to back. Reading scattered rows
    # straight from $SCRATCH (Lustre) is very slow, for both the subset copy and shuffling.
    splits = load_from_disk(tokenized_path, keep_in_memory=True)
    train_tokenized = random_subset(splits["train"], train_size, seed)
    valid_tokenized = random_subset(splits["valid"], valid_size, SPLIT_SEED)
    test_tokenized = splits["test"]

    collate_fn = PadCollator(tokenizer.pad_token_id)
    cuda = torch.cuda.is_available()
    # On a CUDA GPU, worker processes prepare the next batches on the CPU while the GPU trains,
    # into pinned memory so the copy to the GPU can overlap with compute. On the Mac, load in
    # the main process. Workers only pad (no randomness), so they need no seeding.
    num_workers = min(4, max(available_cpus() - 1, 0)) if cuda else 0
    options = dict(collate_fn=collate_fn, num_workers=num_workers, pin_memory=cuda,
                   persistent_workers=num_workers > 0)

    train_dataloader = torch.utils.data.DataLoader(
        train_tokenized, batch_size=batch_size, sampler=EpochShuffle(len(train_tokenized), seed), **options)
    valid_dataloader = torch.utils.data.DataLoader(valid_tokenized, batch_size=batch_size, shuffle=False, **options)
    test_dataloader = torch.utils.data.DataLoader(test_tokenized, batch_size=batch_size, shuffle=False, **options)

    return train_dataloader, valid_dataloader, test_dataloader


def loaders_for(cfg, tokenizer):
    """get_dataloaders for a RunConfig, checking the cache was tokenized the way the config says."""
    expected = tokenized_meta(cfg.dataset_name, cfg.tokenizer_name, cfg.max_length)
    return get_dataloaders(tokenizer, cfg.tokenized_path, cfg.batch_size, cfg.train_size, cfg.valid_size,
                           cfg.seed, expected=expected)
