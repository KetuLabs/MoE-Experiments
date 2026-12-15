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
    meta = {"format": FORMAT, "dataset": dataset_name, "tokenizer": tokenizer_name,
            "max_length": max_length, "split_seed": SPLIT_SEED}
    if local_name(dataset_name) is not None:
        meta.update(local_format=LOCAL_FORMAT, tokens_per_epoch=TOKENS_PER_EPOCH)
    return meta


# Local corpora: "local:<name>" trains on data/<name>.txt (moe/data.py downloads them), "local:mixed"
# on all of MIXED at once. Unlike the TinyStories path, documents are never truncated: each document
# + EOS is cut into max_length-token rows, so a long Wikipedia page or Python file is trained on in
# full. Every row is an independent sequence (no context carries over from the row before).
LOCAL_PREFIX = "local:"
LOCAL_FORMAT = 1
# Training tokens per epoch: those of the TinyStories reference run (320,000 random stories,
# runs/pt_moe_8-8-8-8-8-8-8-8_k2_lr0.001_bs64_n320000_s0: 312,760,700 tokens over 5 epochs), so every
# domain trains on the same amount. A corpus with fewer training tokens (GSM8K, ~1M) uses all of them.
TOKENS_PER_EPOCH = 62_552_140
# "local:mixed": every corpus gives TOKENS_PER_EPOCH / len(MIXED) tokens. Large corpora give a random
# subset, small ones are repeated (each pass in a fresh order) until they fill their share.
MIXED = ("TinyStories", "simple_wiki", "python", "gsm8k", "gujarati_wiki")


def local_name(dataset_name):
    """"python" for "local:python", None for a Hugging Face dataset."""
    return dataset_name[len(LOCAL_PREFIX):] if dataset_name.startswith(LOCAL_PREFIX) else None


def split_documents(name):
    """(training documents, held-out documents) of one corpus.

    The held-out documents are the first HELD_OUT of data/<name>.txt (the ones AnalyzeExperts.ipynb
    and moe.routing analyze); TinyStories' are the first HELD_OUT of TinyStories-valid.txt.
    """
    from itertools import islice

    from moe.data import HELD_OUT, documents

    if name == "TinyStories":
        return list(documents("TinyStories-train")), list(islice(documents("TinyStories-valid"), HELD_OUT))
    docs = list(documents(name))
    return docs[HELD_OUT:], docs[:HELD_OUT]


def document_rows(docs, tokenizer, max_length, batch=1_000):
    """Yield, for each document in order, its rows: document + EOS cut into max_length-token pieces."""
    import numpy as np
    from transformers import logging as tf_logging

    verbosity = tf_logging.get_verbosity()
    tf_logging.set_verbosity_error()  # "sequence longer than the model's maximum": expected, we cut it below
    try:
        for start in range(0, len(docs), batch):
            for ids in tokenizer(docs[start:start + batch])["input_ids"]:
                ids = np.asarray(ids + [tokenizer.eos_token_id], dtype=np.int32)
                yield [ids[i:i + max_length] for i in range(0, len(ids), max_length)]
    finally:
        tf_logging.set_verbosity(verbosity)


def take_tokens(docs, tokenizer, max_length, budget, seed, repeat=False):
    """Rows from whole documents in a random order until they hold `budget` tokens.

    Documents are taken whole, except the last, which stops at the row that reaches the budget.
    repeat=False: stop after one pass even if the budget isn't reached. repeat=True: go round again in
    a fresh order (the tokenized rows are kept, so this is only for corpora that fit in memory).
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    rows, tokens, seen = [], 0, []
    for doc_rows in document_rows([docs[i] for i in rng.permutation(len(docs))], tokenizer, max_length):
        if repeat:
            seen.append(doc_rows)
        for row in doc_rows:
            rows.append(row)
            tokens += len(row)
            if tokens >= budget:
                return rows
    while repeat and seen:
        for i in rng.permutation(len(seen)):
            for row in seen[i]:
                rows.append(row)
                tokens += len(row)
                if tokens >= budget:
                    return rows
    return rows


def rows_dataset(rows):
    """A datasets.Dataset with one `input_ids` row per array, built without Python lists of ints."""
    import numpy as np
    import pyarrow as pa
    from datasets import Dataset

    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([len(row) for row in rows], out=offsets[1:])
    flat = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int32)
    return Dataset.from_dict({"input_ids": pa.LargeListArray.from_arrays(pa.array(offsets), pa.array(flat))})


def held_out_rows(held, tokenizer, max_length):
    """(valid rows, test rows): the held-out documents halved at random with SPLIT_SEED, every row kept."""
    import numpy as np

    order = np.random.default_rng(SPLIT_SEED).permutation(len(held))
    halves = order[:len(held) // 2], order[len(held) // 2:]
    return [[row for doc_rows in document_rows([held[i] for i in half], tokenizer, max_length) for row in doc_rows]
            for half in halves]


def tokenize_local(dataset_name, tokenizer, max_length, tokenized_path):
    """Build the train/valid/test splits of "local:<name>" and save them like tokenize_and_save does.

    train: TOKENS_PER_EPOCH tokens of the corpus's training documents (all of them if it has fewer),
    chosen with SPLIT_SEED; run.py's train_size can subsample it further, but the domain configs leave
    it at None. valid/test: every row of half the held-out documents each (for "mixed", those of every
    corpus together).
    """
    name = local_name(dataset_name)
    corpora = MIXED if name == "mixed" else (name,)
    splits = {"train": [], "valid": [], "test": []}
    sources = {}
    for index, corpus in enumerate(corpora):
        train_docs, held = split_documents(corpus)
        budget = TOKENS_PER_EPOCH // len(corpora)
        rows = take_tokens(train_docs, tokenizer, max_length, budget, SPLIT_SEED + index, repeat=name == "mixed")
        valid, test = held_out_rows(held, tokenizer, max_length)
        splits["train"] += rows
        splits["valid"] += valid
        splits["test"] += test
        sources[corpus] = {"train_documents": len(train_docs), "train_rows": len(rows),
                           "train_tokens": int(sum(len(row) for row in rows)),
                           "valid_rows": len(valid), "test_rows": len(test)}
        print(f"  {corpus}: {sources[corpus]}", flush=True)
    tokenized = {split: rows_dataset(rows) for split, rows in splits.items()}
    DatasetDict(tokenized).save_to_disk(tokenized_path)
    meta = tokenized_meta(dataset_name, tokenizer.name_or_path, max_length)
    meta["sizes"] = {split: len(rows) for split, rows in splits.items()}
    meta["tokens"] = {split: int(sum(len(row) for row in rows)) for split, rows in splits.items()}
    meta["sources"] = sources
    with open(os.path.join(tokenized_path, META_FILE), "w") as f:
        json.dump(meta, f, indent=2)


def tokenize_and_save(dataset_name, tokenizer, max_length, tokenized_path, num_proc=1):
    """Tokenize the whole dataset once and save train/valid/test to disk.
    - The validation split is halved into valid and test, always with SPLIT_SEED, so every run
      (any seed) is scored on the same stories.
    - "local:<name>" reads the corpora in data/ instead (see tokenize_local).
    num_proc: processes for tokenization (match the CPUs the job has)
    """
    if local_name(dataset_name) is not None:
        return tokenize_local(dataset_name, tokenizer, max_length, tokenized_path)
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
