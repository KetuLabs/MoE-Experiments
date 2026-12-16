"""What a set of configs still needs before it can train: corpora to download, caches to tokenize.

    python -m moe.prepare <config.json | folder> ...

prints one line per missing piece ("download <name>", "tokenize <config>"), for slurm/submit.sh to act
on. Standard library only, so it also runs where torch isn't installed.
"""

import os
import sys
from pathlib import Path

from moe import data
from moe.config import RunConfig

LOCAL_PREFIX = "local:"


def config_files(targets):
    """The configs named by `targets`: files as given, folders as slurm/array.sh reads them (symlinks skipped)."""
    files = []
    for target in map(Path, targets):
        if target.is_dir():
            files += sorted(path for path in target.glob("*.json") if not path.is_symlink())
        elif target.is_file():
            files.append(target)
        else:
            raise FileNotFoundError(f"{target} is neither a config file nor a folder")
    return files


def corpora(dataset_name):
    """The corpora of data/ a config trains on: [] for a Hugging Face dataset, every MIXED one for local:mixed."""
    if not dataset_name.startswith(LOCAL_PREFIX):
        return []
    name = dataset_name[len(LOCAL_PREFIX):]
    if name == "mixed":
        return list(data.MIXED)
    known = ["TinyStories", *data.DOMAINS]
    if name not in known:
        raise ValueError(f"{dataset_name!r}: unknown corpus, use local:mixed or local:<{'|'.join(known)}>")
    return [name]


def plan(targets):
    """(files to download, {tokenized path: the first config that needs it}), each in order of first need."""
    downloads, tokenize = [], {}
    for path in config_files(targets):
        cfg = RunConfig.load(path)
        for corpus in corpora(cfg.dataset_name):
            for name in data.files_for(corpus):
                if not (data.DATA_DIR / f"{name}.txt").exists() and name not in downloads:
                    downloads.append(name)
        if not os.path.isdir(cfg.tokenized_path):
            tokenize.setdefault(cfg.tokenized_path, str(path))
    return downloads, tokenize


def main(targets):
    if not targets:
        raise SystemExit(__doc__)
    downloads, tokenize = plan(targets)
    for name in downloads:
        print("download", name)
    for config in tokenize.values():
        print("tokenize", config)
    print(f"{len(config_files(targets))} configs: {len(downloads)} files to download, "
          f"{len(tokenize)} caches to tokenize", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
