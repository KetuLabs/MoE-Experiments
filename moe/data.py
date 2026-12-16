"""Text corpora in data/<name>.txt. Download them with `python -m moe.data [name ...]`.

Every file uses the TinyStories layout: documents separated by a line holding <|endoftext|>.
"""

import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
HELD_OUT = 1_000  # The first documents of each extra domain: analyzed and validated on, never trained on.
# The corpora of "local:mixed" (moe/dataset.py); every one of them has files in data/.
MIXED = ("TinyStories", "simple_wiki", "python", "gsm8k", "gujarati_wiki")
# name -> (dataset, config, function from a row to its text, MB to keep or None for everything)
DOMAINS = {
    "simple_wiki": ("wikimedia/wikipedia", "20231101.simple", lambda row: row["text"], None),
    "python": ("codeparrot/codeparrot-clean", None, lambda row: row["content"], 1_000),  # The full corpus is ~50 GB.
    "gsm8k": ("openai/gsm8k", "main", lambda row: f"{row['question']}\n{row['answer']}", None),
    "gujarati_wiki": ("wikimedia/wikipedia", "20231101.gu", lambda row: row["text"], None),
}


def documents(name):
    """Yield the documents of data/<name>.txt, e.g. "TinyStories-valid" or "python"."""
    lines = []
    with (DATA_DIR / f"{name}.txt").open(encoding="utf-8") as source:
        for line in source:
            if line.strip() == "<|endoftext|>":
                document = "".join(lines).strip()
                lines.clear()
                if document:
                    yield document
            else:
                lines.append(line)


def files_for(corpus):
    """The names (as `python -m moe.data` takes them) of the files a corpus is trained and scored from."""
    return ["TinyStories-train", "TinyStories-valid"] if corpus == "TinyStories" else [corpus]


def download_tinystories(split):
    from huggingface_hub import hf_hub_download

    hf_hub_download("roneneldan/TinyStories", f"TinyStories-{split}.txt", repo_type="dataset", local_dir=DATA_DIR)


def download_domain(name):
    from datasets import load_dataset

    dataset, config, get_text, max_mb = DOMAINS[name]
    rows = load_dataset(dataset, config, split="train", streaming=True).shuffle(seed=0, buffer_size=10_000)
    size = 0
    part = DATA_DIR / f"{name}.txt.part"  # Renamed when complete, so an interrupted download is never mistaken for data.
    with part.open("w", encoding="utf-8") as out:
        for row in rows:
            text = get_text(row).strip()
            if text and "<|endoftext|>" not in text:
                out.write(f"{text}\n<|endoftext|>\n")
                size += len(text.encode())
                if max_mb and size >= max_mb * 1_000_000:
                    break
    part.replace(DATA_DIR / f"{name}.txt")


if __name__ == "__main__":
    names = sys.argv[1:] or ["TinyStories-valid", "TinyStories-train", *DOMAINS]
    DATA_DIR.mkdir(exist_ok=True)
    for name in names:
        print(f"Downloading {name}", flush=True)
        if name.startswith("TinyStories-"):
            download_tinystories(name.removeprefix("TinyStories-"))
        else:
            download_domain(name)
