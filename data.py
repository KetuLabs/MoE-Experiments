import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from config import available_cpus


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
    """A random sample of `size` examples (the same one for the same seed). None = everything."""
    if size is None:
        return dataset
    return dataset.shuffle(seed=seed).select(range(size)).flatten_indices()


def get_dataloaders(tokenizer, tokenized_path, batch_size=32, train_size=None, valid_size=None, seed=0):
    """Load the tokenized splits and wrap them in DataLoaders.
    - train_size / valid_size take a random subset (fixed by the seed, so every model
    sees the same examples), and None = the whole split.
    """
    splits = load_from_disk(tokenized_path)
    train_tokenized = random_subset(splits["train"], train_size, seed)
    valid_tokenized = random_subset(splits["valid"], valid_size, seed)
    test_tokenized = splits["test"]

    collate_fn = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    # On a CUDA GPU: worker processes pad the next batches on the CPU while the GPU trains,
    # and pinned memory makes the copy to the GPU faster. Elsewhere (Mac): load in the main process.
    if torch.cuda.is_available():
        num_workers = min(4, max(available_cpus() - 1, 0))
        fast = {"num_workers": num_workers, "pin_memory": True}
    else:
        num_workers = 0
        fast = {}
    keep_alive = {"persistent_workers": True} if num_workers > 0 else {}  # don't restart workers every epoch

    train_dataloader = torch.utils.data.DataLoader(train_tokenized, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, **fast, **keep_alive)
    valid_dataloader = torch.utils.data.DataLoader(valid_tokenized, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, **fast, **keep_alive)
    test_dataloader = torch.utils.data.DataLoader(test_tokenized, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, **fast)

    return train_dataloader, valid_dataloader, test_dataloader
