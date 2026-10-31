"""Plots eval_loss_results.json against the eval loss reported in the TinyStories paper."""
import json

import matplotlib.pyplot as plt

PAPER_EVAL_LOSS = 2.08  # Figure 4, hidden size 64, 8 layers (arXiv 2305.07759).

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MEASURED = "#2a78d6"
PAPER = "#a3a29c"

with open("eval_loss_results.json", encoding="utf-8") as f:
    results = json.load(f)

rows = [
    ("Paper (Figure 4)", PAPER_EVAL_LOSS, PAPER),
    ("Measured: per story", results["per_story"]["loss"], MEASURED),
    ("Measured: fixed blocks", results["fixed_blocks"]["loss"], MEASURED),
]

fig, ax = plt.subplots(figsize=(9, 3.9), facecolor=SURFACE, layout="constrained")
ax.set_facecolor(SURFACE)

labels, values, colors = zip(*rows)
positions = range(len(rows))
ax.barh(positions, values, height=0.5, color=colors)
ax.set_yticks(list(positions), labels, color=TEXT_PRIMARY, fontsize=11)
ax.invert_yaxis()

for position, (label, value, _) in enumerate(rows):
    text = f"{value:.2f}" if label.startswith("Paper") else f"{value:.3f}  (+{value - PAPER_EVAL_LOSS:.3f})"
    ax.text(value + 0.04, position, text, va="center", color=TEXT_PRIMARY, fontsize=11)

ax.set_xlim(0, 3.1)
ax.set_xlabel("Eval loss: next-token cross-entropy (lower is better)", color=TEXT_SECONDARY, fontsize=10)
ax.tick_params(axis="x", colors=TEXT_SECONDARY)
ax.tick_params(axis="y", length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#d9d8d3")

fig.suptitle("Measured loss is above the paper's 2.08 under both methods",
             x=0.02, ha="left", color=TEXT_PRIMARY, fontsize=14, fontweight="bold")
ax.set_title(f"{results['model']}, {results['stories_used']:,} stories from {results['file']}",
             loc="left", color=TEXT_SECONDARY, fontsize=10)

fig.savefig("loss_comparison.png", dpi=200, facecolor=SURFACE)
