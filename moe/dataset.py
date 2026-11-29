import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from moe.config import available_cpus


def get_tokenizer(tokenizer_name):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def tokenize_function(sentence, tokenizer, max_length):
    return tokenizer(sentence["text"], truncation=True, max_length=max_length)


def tokenize_and_save(dataset_name, tokenizer, max_length, tokenized_path, seed=0, num_proc=1):
    """Tokenize the whole dataset once and save train/valid/test to disk. 
    - Validation split is halved into valid and test. 
    - Seed fixes that split, so re-tokenizing gives the same valid and test sets.
    num_proc: processes for tokenization (match the CPUs the job has)
    """
    dataset = load_dataset(dataset_name)
    other_datasets = dataset["validation"].train_test_split(test_size=0.5, seed=seed)

    splits = {
        "train": dataset["train"],
        "valid": other_datasets["train"],
        "test": other_datasets["test"],
    }
    fn_kwargs = {"tokenizer": tokenizer, "max_length": max_length}
    tokenized = {
        name: split.map(
            tokenize_function, batched=True, remove_columns=["text"], fn_kwargs=fn_kwargs, num_proc=num_proc
        )
        for name, split in splits.items()
    }
    DatasetDict(tokenized).save_to_disk(tokenized_path)


def random_subset(dataset, size, seed):
    """A random sample of `size` examples (the same one for the same seed). None = everything.

    The row numbers are sorted, so the one-time copy (flatten_indices) reads the dataset front
    to back instead of jumping around. datasets caches that copy next to the tokenized data,
    so later runs with the same size and seed load it directly. The DataLoader shuffles anyway.
    """
    if size is None:
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:size].sort().values
    return dataset.select(indices.tolist()).flatten_indices()


def get_dataloaders(tokenizer, tokenized_path, batch_size=32, train_size=None, valid_size=None, seed=0):
    """Load the tokenized splits and wrap them in DataLoaders.
    - train_size / valid_size take a random subset (fixed by the seed, so every model
    sees the same examples), and None = the whole split.
    """
    # Read the tokenized data (~2.3 GB) into RAM once, front to back. Reading scattered rows
    # straight from $SCRATCH (Lustre) is very slow, for both the subset copy and shuffling.
    splits = load_from_disk(tokenized_path, keep_in_memory=True)
    train_tokenized = random_subset(splits["train"], train_size, seed)
    valid_tokenized = random_subset(splits["valid"], valid_size, seed)
    test_tokenized = splits["test"]

    # Pad each batch to a multiple of 64 tokens (64/128/192/256), so torch.compile only sees
    # a few different shapes instead of recompiling for every new batch length.
    collate_fn = DataCollatorForLanguageModeling(tokenizer, mlm=False, pad_to_multiple_of=64)

    # On a CUDA GPU, worker processes prepare the next batches on the CPU while the GPU trains.
    # On the Mac, load in the main process.
    num_workers = min(4, max(available_cpus() - 1, 0)) if torch.cuda.is_available() else 0

    train_dataloader = torch.utils.data.DataLoader(train_tokenized, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers)
    valid_dataloader = torch.utils.data.DataLoader(valid_tokenized, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    test_dataloader = torch.utils.data.DataLoader(test_tokenized, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)

    return train_dataloader, valid_dataloader, test_dataloader
