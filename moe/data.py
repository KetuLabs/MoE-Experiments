"""Text corpora in data/<name>.txt. Download them with `python -m moe.data [name ...]`.

Every file uses the TinyStories layout: documents separated by a line holding <|endoftext|>.
"""

import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
MAX_MB = 50  # Per extra domain; the analysis only reads the first thousand documents.
# name -> (dataset, config, function from a row to its text)
DOMAINS = {
    "simple_wiki": ("wikimedia/wikipedia", "20231101.simple", lambda row: row["text"]),
    "python": ("codeparrot/codeparrot-clean", None, lambda row: row["content"]),
    "gsm8k": ("openai/gsm8k", "main", lambda row: f"{row['question']}\n{row['answer']}"),
    "gujarati_wiki": ("wikimedia/wikipedia", "20231101.gu", lambda row: row["text"]),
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


def download_tinystories(split):
    from huggingface_hub import hf_hub_download

    hf_hub_download("roneneldan/TinyStories", f"TinyStories-{split}.txt", repo_type="dataset", local_dir=DATA_DIR)


def download_domain(name):
    from datasets import load_dataset

    dataset, config, get_text = DOMAINS[name]
    rows = load_dataset(dataset, config, split="train", streaming=True).shuffle(seed=0, buffer_size=10_000)
    size = 0
    with (DATA_DIR / f"{name}.txt").open("w", encoding="utf-8") as out:
        for row in rows:
            text = get_text(row).strip()
            if text and "<|endoftext|>" not in text:
                out.write(f"{text}\n<|endoftext|>\n")
                size += len(text.encode())
                if size >= MAX_MB * 1_000_000:
                    break


if __name__ == "__main__":
    names = sys.argv[1:] or ["TinyStories-valid", "TinyStories-train", *DOMAINS]
    DATA_DIR.mkdir(exist_ok=True)
    for name in names:
        print(f"Downloading {name}", flush=True)
        if name.startswith("TinyStories-"):
            download_tinystories(name.removeprefix("TinyStories-"))
        else:
            download_domain(name)
