"""Download small text samples from other domains: `uv run download_data.py`.

Each domain becomes data/<name>.txt in the TinyStories layout: documents separated
by a line holding <|endoftext|>.
"""

from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).with_name("data")
# name -> (dataset, config, function from a row to its text, MB to keep or None for everything)
DOMAINS = {
    # The full corpus is ~50 GB of text, so keep 1 GB.
    "python": ("codeparrot/codeparrot-clean", None, lambda row: row["content"], 1_000),
    "simple_wiki": ("wikimedia/wikipedia", "20231101.simple", lambda row: row["text"], None),
    "gujarati_wiki": ("wikimedia/wikipedia", "20231101.gu", lambda row: row["text"], None),
    "gsm8k": ("openai/gsm8k", "main", lambda row: f"{row['question']}\n{row['answer']}", None),
}


def download(name, dataset, config, get_text, max_mb):
    path = DATA_DIR / f"{name}.txt"
    rows = load_dataset(dataset, config, split="train", streaming=True)
    rows = rows.shuffle(seed=0, buffer_size=10_000)
    size = documents = 0
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            text = get_text(row).strip()
            if not text or "<|endoftext|>" in text:
                continue
            out.write(f"{text}\n<|endoftext|>\n")
            size += len(text.encode())
            documents += 1
            if max_mb and size >= max_mb * 1_000_000:
                break
    print(f"{name}: {documents:,} documents, {size / 1e6:.1f} MB -> {path}", flush=True)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    import sys
    for name, (dataset, config, get_text, max_mb) in DOMAINS.items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        download(name, dataset, config, get_text, max_mb)
