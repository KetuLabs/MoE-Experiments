"""Look inside the experts: what kinds of tokens each one takes, with examples.

Everything starts from a routing log made by routing.record_routing (one row per token).

Two ideas are used throughout:
    weight  How much of a token's MLP output comes from an expert (0 if it wasn't picked).
            With top-2 routing the two picked experts' weights sum to 1. An expert's
            "share" is its average weight: the fraction of the layer's work it does.
    lift    How much more weight an expert gives some group of tokens (e.g. verbs) than
            it gives tokens on average. 3x = the expert takes verbs three times as much
            as its usual share; 0.2x = it mostly leaves verbs to other experts.
"""

import html

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from matplotlib.colors import LinearSegmentedColormap

from moe.routing import ablate, encode, record_routing

# Expert colors, in fixed order (expert 0 is always blue, ...). Light tints for highlighting text.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TINTS = ["#bcd5f3", "#f8c8b4", "#b0e5d2", "#f8dda3", "#f6d0de", "#a8d6a8", "#cdc6f2", "#f5baba"]
# Lift heatmaps: pale = average or less, dark blue = strongly preferred.
PREFER_COLORS = LinearSegmentedColormap.from_list("prefer", ["#f7f7f5", "#9ec5f4", "#2a78d6", "#0d366b"])
# Domain heatmaps: blue = less work than on the first domain, gray = same, red = more.
CHANGE_COLORS = LinearSegmentedColormap.from_list("change", ["#2a78d6", "#f0efec", "#e34948"])

# spaCy's part-of-speech tags, renamed, in the order they are shown.
WORD_TYPES = {
    "NOUN": "noun", "PROPN": "name", "PRON": "pronoun", "VERB": "verb", "AUX": "was/is/can",
    "ADJ": "adjective", "ADV": "adverb", "DET": "the/a/his", "ADP": "preposition",
    "CCONJ": "and/but/or", "SCONJ": "when/because", "PART": "to/not/'s", "INTJ": "interjection",
    "NUM": "number", "PUNCT": "punctuation", "SPACE": "newline", "EOS": "end of story",
}


# ---------------------------------------------------------------------------- basics

def expert_weights(routing, layer):
    """(N, E): every token's mixing weight for every expert of `layer` (0 where not picked)."""
    # One extra last column: unused slots (expert -1, in layers with a smaller k) land there and are dropped.
    weights = np.zeros((len(routing["token"]), routing["num_experts"][layer] + 1))
    np.put_along_axis(weights, routing["experts"][:, layer].astype(np.int64), routing["weights"][:, layer], axis=1)
    return weights[:, :-1]


def show_token(tokenizer, token):
    """A token as readable text: leading space dropped, newline as ⏎, end of story as <end>."""
    if token == tokenizer.eos_token_id:
        return "<end>"
    text = tokenizer.decode(token)
    return text.strip(" ").replace("\n", "⏎") or "␣"


def word_types(docs, tokenizer, nlp):
    """The word type (see WORD_TYPES) of every token in routing order, tagged by spaCy in context."""
    encoded = encode(docs, tokenizer, return_offsets_mapping=True)
    types = []
    for doc, offsets, mask, ids in zip(nlp.pipe(docs), encoded.offset_mapping, encoded.attention_mask,
                                       encoded.input_ids):
        starts = np.array([word.idx for word in doc])
        for (_, end), keep, token in zip(offsets.tolist(), mask.tolist(), ids.tolist()):
            if keep:
                word = doc[max(np.searchsorted(starts, end - 1, side="right") - 1, 0)]
                tag = "EOS" if token == tokenizer.eos_token_id else word.pos_
                types.append(WORD_TYPES.get(tag, "other"))
    return np.array(types)


def lift_table(routing, types, layer, min_share=0.003):
    """Experts x word types: the lift of each word type for each expert (see the module docstring).

    Word types that make up less than `min_share` of the tokens are left out.
    """
    weights = expert_weights(routing, layer)
    columns = [name for name in WORD_TYPES.values() if (types == name).mean() >= min_share]
    lift = {name: weights[types == name].mean(0) / weights.mean(0) for name in columns}
    return pd.DataFrame(lift, index=pd.Index(range(weights.shape[1]), name="expert"))


def expert_labels(routing, types, layer, n=2):
    """A short name for each expert: the word types it prefers most (high lift, and at least 5% of its work).

    "High" is 1.5x, lowered for busy experts: one doing 60% of the work can't exceed 1/0.6 = 1.7x.
    """
    weights = expert_weights(routing, layer)
    lift = lift_table(routing, types, layer)
    labels = []
    for expert, share in enumerate(weights.mean(0)):
        work = {name: weights[types == name, expert].sum() / weights[:, expert].sum() for name in lift.columns}
        needed = min(1.5, 1 + 0.4 * (1 / share - 1))
        liked = [name for name in lift.loc[expert].sort_values(ascending=False).index
                 if lift.loc[expert, name] >= needed and work[name] >= 0.05]
        labels.append(", ".join(liked[:n]) or "a bit of everything")
    return labels


def signature_tokens(routing, tokenizer, layer, expert, n=8, min_count=30):
    """Tokens (seen at least `min_count` times) that give this expert the highest average weight."""
    weights = expert_weights(routing, layer)[:, expert]
    vocab = len(tokenizer)
    count = np.bincount(routing["token"], minlength=vocab)
    mean = np.bincount(routing["token"], weights, vocab) / np.maximum(count, 1)
    mean[count < min_count] = -1
    return _distinct(tokenizer, np.argsort(-mean), n, lambda t: f"{mean[t]:.0%}")


def busiest_tokens(routing, tokenizer, layer, expert, n=6):
    """Tokens that make up most of this expert's work, with the share of its work each one is."""
    weights = expert_weights(routing, layer)[:, expert]
    work = np.bincount(routing["token"], weights, len(tokenizer))
    work /= work.sum()
    return _distinct(tokenizer, np.argsort(-work), n, lambda t: f"{work[t]:.0%}")


def _distinct(tokenizer, ranked, n, note):
    """The first `n` tokens of `ranked` that read differently (' The' and 'The' count once)."""
    shown, seen = [], set()
    for token in ranked:
        text = show_token(tokenizer, token)
        if text.lower() not in seen:
            seen.add(text.lower())
            shown.append(f"{text} ({note(token)})")
        if len(shown) == n:
            break
    return "  ".join(shown)


# ---------------------------------------------------------------------------- tables

def _accuracy(experts, clues, train):
    """How often you'd guess the top expert right by picking, for each clue value, the expert that
    value usually goes to (learned on `train` rows, checked on the rest)."""
    _, clues = np.unique(clues, return_inverse=True)
    counts = np.zeros((clues.max() + 1, experts.max() + 1))
    np.add.at(counts, (clues[train], experts[train]), 1)
    counts[counts.sum(1) == 0] = np.bincount(experts[train], minlength=counts.shape[1])  # unseen clue
    return (counts.argmax(1)[clues[~train]] == experts[~train]).mean()


def layer_summary(routing, types):
    """Per layer: is there any specialization, and what decides which expert a token goes to?

    The "guess ..." columns: how often you would guess each token's top expert correctly if you
    knew nothing (always guess the busiest expert), only the token itself, only its word type,
    or only its position. Learned on half of the documents, checked on the other half.
    """
    train = routing["doc"] % 2 == 0
    rows = []
    for layer, num_experts in enumerate(routing["num_experts"]):
        weights = expert_weights(routing, layer)
        top = routing["experts"][:, layer, 0]
        guess = {"guess: nothing": _accuracy(top, np.zeros_like(top), train),
                 "guess: from token": _accuracy(top, routing["token"], train),
                 "guess: from word type": _accuracy(top, types, train),
                 "guess: from position": _accuracy(top, routing["position"] // 16, train)}
        if weights.std(0).max() < 0.05:
            verdict = "no: every token gets nearly the same mix, so the experts act as one MLP"
        elif guess["guess: nothing"] > 0.9:
            verdict = "barely: one expert wins almost every token"
        elif guess["guess: from token"] > 0.9:
            verdict = "yes, by token: each word has its own expert"
        else:
            verdict = "yes, by context: the same word can go to different experts"
        rows.append(dict(layer=layer, experts=num_experts, busiest_share=weights.mean(0).max(),
                         **guess, specialized=verdict))
    return pd.DataFrame(rows).style.hide().format("{:.0%}", subset=["busiest_share", *guess])


def expert_summary(routing, tokenizer, types):
    """One row per expert in the whole model: its share of the layer's work, the word types it
    prefers, and its signature tokens (with the average weight each gives it)."""
    rows = []
    for layer, num_experts in enumerate(routing["num_experts"]):
        labels = expert_labels(routing, types, layer)
        shares = expert_weights(routing, layer).mean(0)
        for expert in range(num_experts):
            rows.append(dict(layer=layer, expert=expert, share=shares[expert], prefers=labels[expert],
                             signature_tokens=signature_tokens(routing, tokenizer, layer, expert)))
    table = pd.DataFrame(rows).style.hide().format({"share": "{:.0%}"})
    return table.set_properties(subset=["prefers", "signature_tokens"], **{"text-align": "left"})


# ---------------------------------------------------------------------------- plots

def plot_word_types(routing, types, layers=None, headline=None):
    """One heatmap per layer: rows are experts, columns are word types, the number is the lift.

    Dark = the expert takes that word type far more than its usual share. Pale = average or less
    (a number near 0 means the expert almost never sees that word type). Every panel carries the word types
    along its top, and the color key sits in its own column to the right, clear of the cells.
    """
    layers = range(len(routing["num_experts"])) if layers is None else list(layers)
    tables = [lift_table(routing, types, layer) for layer in layers]
    label_space = 0.95  # inches above each panel for its word-type labels
    heights = [0.36 * len(t) for t in tables]
    head = 0.45 if headline else 0.1
    total = sum(heights) + label_space * len(tables) + head + 0.3
    fig = plt.figure(figsize=(12, total))
    left, right = 0.2, 0.86
    y = 1 - head / total
    image = None
    for layer, table, h in zip(layers, tables, heights):
        y -= label_space / total
        ax = fig.add_axes((left, y - h / total, right - left, h / total))
        y -= h / total
        values = table.to_numpy()
        image = ax.imshow(np.log2(np.clip(values, 1, 8)), cmap=PREFER_COLORS, vmin=0, vmax=3, aspect="auto")
        for (row, col), value in np.ndenumerate(values):
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if value > 3 else ("#0b0b0b" if value >= 1 else "#9a9994"))
        labels = expert_labels(routing, types, layer)
        ax.set_yticks(range(len(table)), [f"L{layer} expert {e}: {label}" for e, label in enumerate(labels)],
                      fontsize=8)
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=35, fontsize=8, ha="left")
        ax.tick_params(labeltop=True, labelbottom=False, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar_height = min(2.2, sum(heights)) / total
    cax = fig.add_axes((0.89, 1 - head / total - label_space / total - bar_height, 0.015, bar_height))
    bar = fig.colorbar(image, cax=cax)
    bar.set_ticks([0, 1, 2, 3], labels=["≤1x", "2x", "4x", "8x"])
    bar.set_label("lift (how much more\nthan its usual share)", fontsize=8.5)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=0)
    if headline:
        fig.suptitle(headline, x=0.01, y=1 - 0.15 / total, ha="left", va="top", fontsize=12.5, fontweight="bold",
                     color="#191919")
    plt.show()


def plot_domains(logs, layers=None):
    """Each expert's share of the work on different kinds of text, one heatmap per layer.

    `logs` maps a domain name to its routing log. Numbers are shares; color is the change from the
    first domain (red = this expert does more of the work on that kind of text).
    """
    names = list(logs)
    num_experts = logs[names[0]]["num_experts"]
    layers = range(len(num_experts)) if layers is None else list(layers)
    fig, axes = plt.subplots(1, len(layers), figsize=(2.1 * len(layers), 4), squeeze=False, sharey=False)
    for ax, layer in zip(axes[0], layers):
        shares = np.array([expert_weights(logs[name], layer).mean(0) for name in names]).T  # (E, domains)
        change = np.log2(np.clip(shares / shares[:, :1], 1 / 8, 8))
        ax.imshow(change, cmap=CHANGE_COLORS, vmin=-3, vmax=3, aspect="auto")
        for (row, col), value in np.ndenumerate(shares):
            ax.text(col, row, f"{value:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if abs(change[row, col]) > 2 else "#0b0b0b")
        ax.set_yticks(range(len(shares)), [f"e{e}" for e in range(len(shares))], fontsize=8)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"layer {layer}", fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"share of each layer's work (color: change from {names[0]})", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------- looking at text

def _snippet(routing, tokenizer, row, color, before=10, after=3):
    """HTML for the tokens around `row` in its document, with `row` highlighted."""
    doc = routing["doc"]
    start, end = row, row
    while start > 0 and row - start < before and doc[start - 1] == doc[row]:
        start -= 1
    while end + 1 < len(doc) and end - row < after and doc[end + 1] == doc[row]:
        end += 1
    text = lambda rows: html.escape(tokenizer.decode(routing["token"][rows])).replace("\n", "⏎ ")
    focus = html.escape(tokenizer.decode(routing["token"][row]).replace("\n", "⏎"))
    return (f"…{text(slice(start, row))}<b style='background:{color};color:#0b0b0b;padding:0 2px'>{focus}</b>"
            f"<span style='opacity:.5'>{text(slice(row + 1, end + 1))}</span>")


def examples(routing, tokenizer, layer, expert, n=6, seed=0):
    """Rows where `expert` gets a large weight, picked at random but one per distinct token."""
    weights = expert_weights(routing, layer)[:, expert]
    rng = np.random.default_rng(seed)
    strong = np.flatnonzero(weights >= np.quantile(weights[weights > 0], 0.75))
    picked, seen = [], set()
    for row in rng.permutation(strong):
        if routing["token"][row] not in seen:
            seen.add(routing["token"][row])
            picked.append(row)
        if len(picked) == n:
            break
    return picked


def show_experts(routing, tokenizer, types, layer):
    """A card for every expert of one layer: what it prefers, its signature and busiest tokens,
    and real snippets where it gets a large weight (the highlighted token is the one routed)."""
    labels = expert_labels(routing, types, layer)
    shares = expert_weights(routing, layer).mean(0)
    cards = []
    for expert, label in enumerate(labels):
        snippets = "".join(f"<li>{_snippet(routing, tokenizer, row, TINTS[expert % 8])}</li>"
                           for row in examples(routing, tokenizer, layer, expert))
        cards.append(f"""
        <div style="border-left:6px solid {COLORS[expert % 8]};padding:4px 12px;margin:10px 0">
          <div style="font-size:1.1em"><b>Layer {layer}, expert {expert}</b> · {shares[expert]:.0%} of the work
               · prefers <b>{html.escape(label)}</b></div>
          <div><b>Signature tokens</b> (average weight they give it):
               <code>{html.escape(signature_tokens(routing, tokenizer, layer, expert))}</code></div>
          <div><b>Most of its work</b> (share of its total weight):
               <code>{html.escape(busiest_tokens(routing, tokenizer, layer, expert))}</code></div>
          <ul style="margin:4px 0;font-family:monospace;font-size:.9em">{snippets}</ul>
        </div>""")
    return HTML("".join(cards))


def show_text(routing, tokenizer, types, layer, doc):
    """One document with every token highlighted in the color of its top expert in `layer`.
    Hover over a token to see its picked experts and their weights."""
    labels = expert_labels(routing, types, layer)
    spans = []
    for row in np.flatnonzero(routing["doc"] == doc):
        chosen, weights = routing["experts"][row, layer], routing["weights"][row, layer]
        tip = ", ".join(f"expert {e}: {w:.0%}" for e, w in zip(chosen, weights) if e >= 0)
        text = html.escape(tokenizer.decode(routing["token"][row]))
        spans.append(f'<span title="{tip}" style="background:{TINTS[chosen[0] % 8]};color:#0b0b0b">{text}</span>')
    legend = " ".join(f'<span style="background:{TINTS[e % 8]};color:#0b0b0b;padding:1px 6px">'
                      f'expert {e}: {html.escape(label)}</span>' for e, label in enumerate(labels))
    return HTML(f"<p><b>Layer {layer}</b> &nbsp; {legend}</p>"
                f"<p style='white-space:pre-wrap;line-height:1.7'>{''.join(spans)}</p>")


def split_words(routing, tokenizer, layer, n=10, min_count=200):
    """Common tokens whose top expert in `layer` varies most from one occurrence to the next.
    These are the clearest places to see routing that depends on context (see show_word)."""
    top = routing["experts"][:, layer, 0]
    tokens, counts = np.unique(routing["token"], return_counts=True)
    rows = []
    for token, count in zip(tokens, counts):
        if count < min_count:
            continue
        split = np.bincount(top[routing["token"] == token], minlength=routing["num_experts"][layer]) / count
        rows.append(dict(token=show_token(tokenizer, token), count=count, most_common_expert_share=split.max(),
                         experts=", ".join(f"{e}: {s:.0%}" for e, s in enumerate(split) if s >= 0.05)))
    table = pd.DataFrame(rows).sort_values("most_common_expert_share").head(n)
    return table.style.hide().format({"most_common_expert_share": "{:.0%}"})


def show_word(routing, tokenizer, layer, word, n=5, seed=0, min_share=0.01):
    """Snippets of one word (e.g. " to") grouped by which expert it went to in `layer`
    (experts that get less than `min_share` of its occurrences are skipped).

    If the groups differ in meaning (e.g. "to" before a verb vs. before a place), the router is
    reading context, not just the word.
    """
    token = tokenizer.encode(word)
    assert len(token) == 1, f"{word!r} is {len(token)} tokens; pass a single token (mind the leading space)"
    top = routing["experts"][:, layer, 0]
    rows = np.flatnonzero(routing["token"] == token[0])
    rng = np.random.default_rng(seed)
    parts = [f"<p><b>{html.escape(repr(word))}</b> in layer {layer}: seen {len(rows):,} times</p>"]
    for expert in np.unique(top[rows]):
        mine = rows[top[rows] == expert]
        if len(mine) < min_share * len(rows):
            continue
        snippets = "".join(f"<li>{_snippet(routing, tokenizer, row, TINTS[expert % 8])}</li>"
                           for row in rng.choice(mine, min(n, len(mine)), replace=False))
        parts.append(f"<div style='border-left:6px solid {COLORS[expert % 8]};padding:2px 12px;margin:6px 0'>"
                     f"<b>expert {expert}</b> · {len(mine) / len(rows):.0%} of the time"
                     f"<ul style='margin:2px 0;font-family:monospace;font-size:.9em'>{snippets}</ul></div>")
    return HTML("".join(parts))


# ---------------------------------------------------------------------------- knocking experts out

def ablation_table(model, tokenizer, docs, n=5, min_count=5):
    """What breaks when each expert is knocked out (its tokens fall back to their next-best expert); see
    ablation_numbers for the columns. A styled table."""
    return style_ablation(ablation_numbers(model, tokenizer, docs, n, min_count))


def style_ablation(numbers):
    """ablation_numbers as a styled table, with a bar for the overall loss increase."""
    table = numbers.style.hide().format("{:+.2f}", subset=["loss_up_overall", "loss_up_its_tokens"])
    table = table.format("{:.0%}", subset=["routed_here"])
    table = table.bar(subset=["loss_up_overall"], color="#f5baba", vmin=0)
    return table.set_properties(subset=["breaks"], **{"text-align": "left"})


def ablation_numbers(model, tokenizer, docs, n=5, min_count=5):
    """What breaks when each expert is knocked out (its tokens fall back to their next-best expert).

    loss_up_overall    increase in average next-token loss over all tokens
    loss_up_its_tokens increase on just the tokens that were routed to the expert
    routed_here        share of tokens that use the expert (in any of their k slots)
    breaks             the predictions hurt most, as "token → next token (loss increase)": after
                       the token on the left, the model gets much worse at predicting the one on the right
    """
    base = record_routing(model, tokenizer, docs)
    vocab, tokens = len(tokenizer), base["token"]
    following = np.append(tokens[1:], 0)  # next token (only used where next_loss exists)
    rows = []
    for layer, num_experts in enumerate(base["num_experts"]):
        for expert in range(num_experts):
            with ablate(model, layer, expert):
                knocked_out = record_routing(model, tokenizer, docs)
            delta = knocked_out["next_loss"] - base["next_loss"]
            routed = (base["experts"][:, layer] == expert).any(1) & ~np.isnan(delta)
            pairs, index, counts = np.unique(tokens[routed] * vocab + following[routed],
                                             return_inverse=True, return_counts=True)
            mean = np.bincount(index, delta[routed]) / counts
            mean[counts < min_count] = -np.inf
            breaks = {}  # Keyed by text, so " I → want" and "I → want" show once.
            for p in np.argsort(-mean):
                if len(breaks) == n or not np.isfinite(mean[p]):
                    break
                text = f"{show_token(tokenizer, pairs[p] // vocab)} → {show_token(tokenizer, pairs[p] % vocab)}"
                breaks.setdefault(text, f"{text} (+{mean[p]:.1f})")
            rows.append(dict(layer=layer, expert=expert, loss_up_overall=np.nanmean(delta),
                             loss_up_its_tokens=delta[routed].mean(), routed_here=routed.mean(),
                             breaks="   ".join(breaks.values())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- across runs

def layer_numbers(routing, types):
    """layer_summary's numbers as a plain DataFrame, one row per layer, plus:

    evenness     how evenly the layer spreads its top-k choices over its experts on these documents
                 (moe.dynamics.evenness: 1 = every expert equally often, 0 = always the same k experts)
    type_fixes   the share of wrong "guess: nothing" answers that knowing the word type fixes:
                 (guess from word type - guess nothing) / (1 - guess nothing). 0 = word type says nothing
                 about the expert; 1 = it tells you the expert every time. Comparable across expert counts.
    token_fixes  the same for knowing the token itself.
    type_gain    guess from word type - guess nothing, in accuracy points (no denominator).
    type_nmi     normalized mutual information between the top expert and the word type, over every token
                 (0 = independent, 1 = one gives the other away). It has no "guess nothing" baseline at all,
                 so it checks that type_fixes doesn't rise only because the busiest expert's share falls.
    """
    from moe.dynamics import evenness

    train = routing["doc"] % 2 == 0
    rows = []
    for layer, num_experts in enumerate(routing["num_experts"]):
        chosen = routing["experts"][:, layer]
        chosen = chosen[:, chosen[0] >= 0] if (chosen[0] >= 0).any() else chosen
        k = chosen.shape[1]
        shares = np.bincount(chosen.ravel(), minlength=num_experts) / chosen.size
        top = chosen[:, 0]
        nothing = _accuracy(top, np.zeros_like(top), train)
        by_type = _accuracy(top, types, train)
        by_token = _accuracy(top, routing["token"], train)
        rows.append(dict(layer=layer, experts=num_experts, top_k=k,
                         evenness=evenness(list(shares), k) if k < num_experts else np.nan,
                         busiest_share=expert_weights(routing, layer).mean(0).max(),
                         guess_nothing=nothing, guess_type=by_type, guess_token=by_token,
                         type_fixes=(by_type - nothing) / (1 - nothing) if nothing < 1 else np.nan,
                         type_gain=by_type - nothing,
                         type_nmi=_mutual_information(top.astype(int), np.unique(types, return_inverse=True)[1]),
                         token_fixes=(by_token - nothing) / (1 - nothing) if nothing < 1 else np.nan))
    return pd.DataFrame(rows)


def randomize_routers(model, seed=0):
    """A copy of the model whose routers are freshly initialized (experts and everything else kept).
    The baseline for specialization: how much does a random projection of the token already sort by type?"""
    import copy

    import torch

    model = copy.deepcopy(model)
    torch.manual_seed(seed)
    for block in model.transformer.h:
        block.mlp.router.gate.reset_parameters()
    return model


# ---------------------------------------------------------------------------- figures that state their finding

def layer_guesses(routing, types):
    """layer_summary's guess accuracies as a plain DataFrame: one row per layer."""
    train = routing["doc"] % 2 == 0
    rows = []
    for layer in range(len(routing["num_experts"])):
        top = routing["experts"][:, layer, 0]
        rows.append({"layer": layer,
                     "nothing (busiest expert)": _accuracy(top, np.zeros_like(top), train),
                     "position in the story": _accuracy(top, routing["position"] // 16, train),
                     "word type": _accuracy(top, types, train),
                     "the token itself": _accuracy(top, routing["token"], train)})
    return pd.DataFrame(rows).set_index("layer")


def plot_layer_guesses(guesses):
    """One row per layer: how often each clue guesses a token's top expert correctly (held-out half)."""
    from moe.dynamics import MUTED, ORANGE_RAMP, TEXT_2, _headline, _percent, _style

    styles = {"nothing (busiest expert)": (MUTED, "o"), "position in the story": ("#8c8c8c", "o"),
              "word type": (ORANGE_RAMP[1], "o"), "the token itself": (ORANGE_RAMP[-1], "o")}
    fig, ax = plt.subplots(figsize=(10, 4.4))
    layers = list(guesses.index)
    for layer in layers:
        row = guesses.loc[layer]
        ax.plot([row.min(), row.max()], [layer, layer], color="#e6e6e6", linewidth=3, zorder=1)
    for name, (color, marker) in styles.items():
        ax.scatter(guesses[name], layers, s=70, color=color, marker=marker, label=name, zorder=3,
                   edgecolors="white", linewidths=1.2)
    ax.set_yticks(layers, [f"layer {i}" for i in layers])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    _percent(ax.xaxis)
    _style(ax, None, "share of tokens whose top expert the clue guesses correctly")
    ax.grid(False, axis="y")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="upper center", ncol=4,
              bbox_to_anchor=(0.5, 1.1), handletextpad=0.2, columnspacing=1.2)
    _headline(fig, "Knowing the token almost gives away its expert early on; later layers depend more on context",
              sub="Each row is a layer; each dot is one clue to a token's top expert. Learned on half the stories, "
                  "checked on the other half.", top=0.8)
    return fig


def plot_specialization_across(across):
    """Two panels sharing one row per model: evenness (left) and the share of guessing errors that the word
    type fixes (right), means over layers. Rows are grouped by sweep."""
    from moe.dynamics import MOE, MUTED, TEXT, TEXT_2, _headline, _percent, _style

    per_model = across.groupby(["group", "label"], sort=False)[["evenness", "type_fixes"]].mean().reset_index()
    groups = list(dict.fromkeys(per_model.group))
    rows, labels, colors, y = [], [], [], 0
    separators = []
    for g in groups:
        part = per_model[per_model.group == g]
        for item in part.itertuples():
            rows.append((y, item.evenness, item.type_fixes))
            labels.append(item.label)
            colors.append(MUTED if g == "random routers" else MOE)
            y += 1
        separators.append((y - len(part), y - 1, g))
        y += 0.8
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 0.3 * y + 2), sharey=True)
    ys = [r[0] for r in rows]
    for ax, column, title in ((left, 1, "Evenness (1 = every expert used equally)"),
                              (right, 2, "Share of guessing errors the word type fixes")):
        values = [r[column] for r in rows]
        ax.hlines(ys, 0, values, color="#e6e6e6", linewidth=2, zorder=1)
        ax.scatter(values, ys, s=55, color=colors, zorder=3, linewidths=0)
        for yy, v in zip(ys, values):
            if v == v:
                ax.annotate(f"{v:.2f}" if column == 1 else f"{v:.0%}", (v, yy), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=7.5, color=TEXT_2)
        ax.set_xlim(0, 1.12 if column == 1 else max(values) * 1.3)
        if column == 2:
            _percent(ax.xaxis)
        _style(ax, title)
        ax.grid(False, axis="y")
    left.set_yticks(ys, labels)
    left.invert_yaxis()
    for start, end, g in separators:
        left.annotate(g, (0, start - 0.6), xycoords=("axes fraction", "data"), fontsize=8.5, color=TEXT,
                      fontweight="bold", va="center", annotation_clip=False)
    _headline(fig, "Balancing makes experts more specialized, not less; the expert count changes evenness, "
                   "not specialization",
              sub="Means over each model's layers, seed 0, 500 held-out stories. Grey: the balanced model with its "
                  "routers re-initialized.", top=1 - 1.05 / (0.3 * y + 2))
    return fig


# ---------------------------------------------------------------------------- a closer look: heatmaps

def _layer_grid(routing, values_of_layer):
    """(L, max E) array from a function giving one value per expert of a layer; NaN past a layer's experts."""
    counts = routing["num_experts"]
    grid = np.full((len(counts), max(counts)), np.nan)
    for layer, count in enumerate(counts):
        grid[layer, :count] = values_of_layer(layer)
    return grid


def plot_load_map(routing):
    """Two heatmaps, layers x experts: each expert's share of its layer's work (mean routing weight), and its
    knock-on: the share of tokens that use it in either slot."""
    from moe.dynamics import _colorbar, _headline, heatmap

    work = _layer_grid(routing, lambda layer: expert_weights(routing, layer).mean(0))
    used = _layer_grid(routing, lambda layer: np.stack([(routing["experts"][:, layer] == e).any(1)
                                                         for e in range(routing["num_experts"][layer])], 1).mean(0))
    layers = [f"layer {i}" for i in range(len(work))]
    experts = [f"e{e}" for e in range(work.shape[1])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(work) + 2))
    image = heatmap(axes[0], work, fmt="{:.0%}", vmin=0, rows=layers, columns=experts,
                    title="Share of the layer's work", xlabel="expert")
    _colorbar(fig, image, axes[0], "share of work", fmt="percent")
    image = heatmap(axes[1], used, fmt="{:.0%}", vmin=0, vmax=1, rows=[""] * len(work), columns=experts,
                    title="Share of tokens that use it (either slot)", xlabel="expert")
    _colorbar(fig, image, axes[1], "share of tokens", fmt="percent")
    k = routing["experts"].shape[2]
    busiest = np.nanmax(work, 1)
    _headline(fig, f"The busiest expert of each layer does {busiest.min():.0%} to {busiest.max():.0%} of its work, "
                   f"where an even split would give {1 / max(routing['num_experts']):.0%}",
              sub=f"An even split would give every expert 1/E of the work and {k}/E of the tokens. "
                  "Mixing weights decide the work; the top-k choice decides the tokens.", top=0.8)
    return fig


def plot_router_confidence(routing, bins=20):
    """How decisive the router is: for every layer, the distribution of the top expert's mixing weight
    (0.5 = a coin flip between the two picks, 1 = all on one expert), with the median marked."""
    from moe.dynamics import BLUES, TEXT_2, _cmap, _headline, _style

    counts = routing["num_experts"]
    k = routing["experts"].shape[2]
    edges = np.linspace(1 / k, 1, bins + 1)
    top = routing["weights"][:, :, 0]
    hist = np.stack([np.histogram(top[:, layer], edges)[0] / len(top) for layer in range(len(counts))])
    fig, ax = plt.subplots(figsize=(11, 0.4 * len(counts) + 1.8))
    image = ax.imshow(hist, cmap=_cmap(BLUES, "blues"), aspect="auto", interpolation="nearest",
                      extent=(edges[0], edges[-1], len(counts) - 0.5, -0.5))
    medians = np.median(top, 0)
    ax.scatter(medians, range(len(counts)), marker="|", s=260, color="#e34948", linewidths=2.2, zorder=3)
    for layer, m in enumerate(medians):
        ax.annotate(f"median {m:.2f}", (edges[-1], layer), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=TEXT_2, annotation_clip=False)
    ax.set_yticks(range(len(counts)), [f"layer {i}" for i in range(len(counts))])
    _style(ax, None, f"weight of the top expert (1/{k} = an even split between the {k} picks, 1 = all on one)")
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, pad=0.09, shrink=0.8, aspect=25)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=TEXT_2, length=0)
    bar.set_label("share of tokens", fontsize=8.5, color=TEXT_2)
    _headline(fig, f"The router leans on its first pick: the median token gives it {medians.min():.2f} to "
                   f"{medians.max():.2f} of its weight, depending on the layer",
              sub="Each row is a layer's distribution of the top expert's weight over all tokens; the red tick is "
                  "the median.", top=0.8)
    return fig


def _mutual_information(a, b):
    """Normalized mutual information of two label arrays: 0 = independent, 1 = one determines the other."""
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1), joint.sum(0)
    nz = joint > 0
    mi = (joint[nz] * np.log(joint[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return mi / np.sqrt(ha * hb) if ha > 0 and hb > 0 else np.nan


def plot_pathways(routing, types=None):
    """Do tokens take fixed paths through the experts? Left: normalized mutual information between the top
    experts of every pair of layers. Right: for the most linked pair of neighbouring layers, how much more
    often than chance each expert of the lower layer hands a token to each expert of the upper one."""
    from moe.dynamics import _colorbar, _headline, heatmap

    top = routing["experts"][:, :, 0].astype(int)
    L = top.shape[1]
    nmi = np.full((L, L), np.nan)
    for i in range(L):
        for j in range(L):
            if i != j:
                nmi[i, j] = _mutual_information(top[:, i], top[:, j])
    neighbours = [nmi[i, i + 1] for i in range(L - 1)]
    lower = int(np.nanargmax(neighbours))
    a, b = top[:, lower], top[:, lower + 1]
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)
    lift = joint / joint.sum() / np.outer(joint.sum(1) / joint.sum(), joint.sum(0) / joint.sum())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    names = [f"L{i}" for i in range(L)]
    image = heatmap(axes[0], nmi, fmt="{:.2f}", vmin=0, rows=names, columns=names,
                    title="How much one layer's expert tells you about another's", xlabel="layer", ylabel="layer")
    _colorbar(fig, image, axes[0], "normalized mutual information")
    image = heatmap(axes[1], np.log2(np.clip(lift, 1 / 8, 8)), fmt="{:.1f}", center=0,
                    rows=[f"e{e}" for e in range(lift.shape[0])], columns=[f"e{e}" for e in range(lift.shape[1])],
                    title=f"Hand-offs from layer {lower} to layer {lower + 1}", xlabel=f"top expert in layer {lower + 1}",
                    ylabel=f"top expert in layer {lower}")
    for text, value in zip(axes[1].texts, lift.ravel()):
        text.set_text(f"{value:.1f}")
    bar = _colorbar(fig, image, axes[1], "times more often than chance")
    bar.set_ticks([-3, -2, -1, 0, 1, 2, 3], labels=["⅛", "¼", "½", "1", "2", "4", "8"])
    _headline(fig, f"Routing is linked across layers: some hand-offs happen {lift.max():.0f} times more often than "
                   "chance, and others almost never",
              sub="Left: 0 = one layer's expert says nothing about the other's, 1 = it gives it away. Right: red = "
                  "more often than if the two layers chose independently.",
              top=0.84)
    return fig


def plot_ablation(numbers):
    """Two heatmaps, layers x experts, from ablation_numbers: the loss increase over all tokens when the expert
    is knocked out, and on just the tokens routed to it."""
    from moe.dynamics import _colorbar, _headline, heatmap

    overall = numbers.pivot(index="layer", columns="expert", values="loss_up_overall")
    own = numbers.pivot(index="layer", columns="expert", values="loss_up_its_tokens")
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(overall) + 2))
    image = heatmap(axes[0], overall, fmt="{:+.2f}", vmin=0, rows=[f"layer {i}" for i in overall.index],
                    columns=[f"e{e}" for e in overall.columns], title="Loss increase over all tokens", xlabel="expert")
    _colorbar(fig, image, axes[0], "increase in next-token loss")
    image = heatmap(axes[1], own, fmt="{:+.2f}", vmin=0, rows=[""] * len(own),
                    columns=[f"e{e}" for e in own.columns], title="Loss increase on the tokens it handles",
                    xlabel="expert")
    _colorbar(fig, image, axes[1], "increase in next-token loss")
    worst_layer = overall.mean(1).idxmax()
    rest = overall.drop(index=worst_layer).to_numpy()
    _headline(fig, f"Layer {worst_layer}'s experts matter most: removing one adds up to "
                   f"{overall.loc[worst_layer].max():.2f} to the loss, against at most {np.nanmax(rest):.2f} elsewhere",
              sub="Each expert is removed in turn; its tokens fall back to their next-best expert. Darker = the model "
                  "suffers more.", top=0.8)
    return fig


def _model_order(across):
    """(group, label) pairs in display order: groups as they first appear, the random routers right after the
    balancing sweep they come from."""
    groups = list(dict.fromkeys(across.group))
    if "random routers" in groups:
        groups.remove("random routers")
        after = next((i for i, g in enumerate(groups) if g.startswith("balancing")), len(groups) - 1)
        groups.insert(after + 1, "random routers")
    pairs = list(dict.fromkeys(zip(across.group, across.label)))
    return [pair for g in groups for pair in pairs if pair[0] == g]


def plot_across_heatmaps(across):
    """Two heatmaps with one row per model and one column per layer: evenness and the word-type fixes,
    grouped by sweep (a bold row names each sweep). The colored table of the original notebook, for every
    model in section 7."""
    from moe.dynamics import TEXT, _colorbar, _headline, heatmap

    order = _model_order(across)
    rows, labels, spacers = [], [], []
    for i, (group, label) in enumerate(order):
        if i == 0 or group != order[i - 1][0]:
            spacers.append(len(rows))
            rows.append(None)
            labels.append(group)
        rows.append((group, label))
        labels.append(label)
    grids = []
    for value in ("evenness", "type_fixes"):
        table = across.pivot_table(index=["group", "label"], columns="layer", values=value, sort=False)
        grids.append(np.array([table.loc[r].to_numpy() if r is not None and r in table.index else np.full(table.shape[1], np.nan)
                               for r in rows]))
    layers = [f"L{i}" for i in sorted(across.layer.unique())]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 0.34 * len(rows) + 2.2), sharey=True)
    percent = lambda v: f"{max(v, 0):.0%}"
    image = heatmap(axes[0], grids[0], fmt="{:.2f}", vmin=0, vmax=1, rows=labels, columns=layers,
                    title="Evenness", xlabel="layer", fontsize=7.5)
    _colorbar(fig, image, axes[0], "evenness")
    image = heatmap(axes[1], grids[1], fmt=percent, vmin=0, rows=labels, columns=layers,
                    title="Share of guessing errors the word type fixes", xlabel="layer", fontsize=7.5)
    _colorbar(fig, image, axes[1], "word type fixes", fmt="percent")
    for ax in axes:
        for text in list(ax.texts):
            if round(text.get_position()[1]) in spacers:
                text.remove()
    for r, tick in enumerate(axes[0].get_yticklabels()):
        if r in spacers:
            tick.set_fontweight("bold")
            tick.set_color(TEXT)
    _headline(fig, "Word type predicts the expert in every balanced layer; it fades where routing collapses and "
                   "almost vanishes with random routers",
              sub="Seed 0, 500 held-out stories. A dash: the layer uses every expert (k = E), so it makes no choice.",
              top=0.89)
    return fig


def plot_model_metrics(across, headline="Every model in section 8 on five measures (means over layers)"):
    """One row per model, one column per measure (mean over layers), each column colored on its own scale and
    labelled with its value. Darker always means the desirable end: more even, a smaller busiest expert, more
    specialized, lower test loss. Test loss is colored within each group, since from-scratch and pretrained
    models are not on the same scale."""
    from moe.dynamics import BLUES, TEXT, TEXT_2, _cmap, _headline

    columns = {"evenness": ("evenness", "{:.2f}", False), "busiest\nexpert's share": ("busiest_share", "{:.0%}", True),
               "word type\nfixes": ("type_fixes", "{:.0%}", False), "token\nfixes": ("token_fixes", "{:.0%}", False),
               "word type\nNMI": ("type_nmi", "{:.2f}", False), "test loss\n(within group)": ("test_loss", "{:.3f}", True)}
    columns = {name: spec for name, spec in columns.items() if spec[0] in across}
    per_model = across.groupby(["group", "label"], sort=False)[[c for c, _, _ in columns.values()]].mean()
    per_model = per_model.reindex(pd.MultiIndex.from_tuples(_model_order(across)))
    groups = [g for g, _ in per_model.index]
    fig, ax = plt.subplots(figsize=(12, 0.36 * len(per_model) + 1.8))
    cmap = _cmap(BLUES, "blues")
    for c, (name, (column, fmt, lower_is_darker)) in enumerate(columns.items()):
        values = per_model[column].to_numpy()
        for r, v in enumerate(values):
            if v != v:
                ax.text(c, r, "–", ha="center", va="center", fontsize=8, color="#bbbbbb")
                continue
            scope = values if column != "test_loss" else values[[g == groups[r] for g in groups]]
            lo, hi = np.nanmin(scope), np.nanmax(scope)
            level = (v - lo) / ((hi - lo) or 1)
            level = 1 - level if lower_is_darker else level
            ax.add_patch(plt.Rectangle((c - 0.48, r - 0.46), 0.96, 0.92, color=cmap(0.12 + 0.75 * level), linewidth=0))
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=8.5,
                    color="white" if level > 0.65 else TEXT)
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylim(len(per_model) - 0.5, -0.5)
    ax.set_xticks(range(len(columns)), list(columns), fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(per_model)), [f"{label}" for _, label in per_model.index], fontsize=8.5)
    for r in range(1, len(groups)):
        if groups[r] != groups[r - 1]:
            ax.axhline(r - 0.5, color=TEXT, linewidth=1)
    for g in dict.fromkeys(groups):
        ax.annotate(g, (len(columns) - 0.5, groups.index(g) - 0.3), xytext=(8, 0), textcoords="offset points",
                    fontsize=8, color=TEXT_2, va="top", annotation_clip=False, style="italic")
    ax.tick_params(length=0, colors=TEXT_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _headline(fig, headline,
              sub="Means over layers. Each column has its own color scale, darker = the desirable end (more even, smaller "
                  "busiest expert, more specialized, lower loss).\nTest loss is scaled within each group; the random "
                  "routers are not a trained model, so they have no test loss.", top=0.8)
    return fig


def plot_specialization_check(across):
    """Is the rise in type_fixes with balancing real, or an effect of its denominator? Three panels, one row per
    model: the two raw guess accuracies (busiest expert, word type) joined by a bar whose length is what the word
    type adds; type_fixes; and the normalized mutual information between word type and top expert, which has no
    baseline in it at all."""
    from moe.dynamics import MOE, MUTED, ORANGE_RAMP, TEXT, TEXT_2, _headline, _percent, _style

    order = _model_order(across)
    per_model = across.groupby(["group", "label"], sort=False)[
        ["guess_nothing", "guess_type", "type_fixes", "type_nmi"]].mean().reindex(pd.MultiIndex.from_tuples(order))
    groups = [g for g, _ in per_model.index]
    ys, y, starts = [], 0, {}
    for i, g in enumerate(groups):
        if i and g != groups[i - 1]:
            y += 0.8
        starts.setdefault(g, y)
        ys.append(y)
        y += 1
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 0.3 * y + 2.3), sharey=True,
                             gridspec_kw={"width_ratios": [1.5, 1, 1], "wspace": 0.12})
    raw, fixes, nmi = axes
    colors = [MUTED if g == "random routers" else MOE for g in groups]
    for yy, row in zip(ys, per_model.itertuples()):
        raw.plot([row.guess_nothing, row.guess_type], [yy, yy], color=ORANGE_RAMP[0], linewidth=5, alpha=0.45,
                 solid_capstyle="butt", zorder=2)
        raw.scatter([row.guess_nothing], [yy], s=40, color="white", edgecolors=TEXT_2, linewidths=1.4, zorder=3)
        raw.scatter([row.guess_type], [yy], s=40, color=ORANGE_RAMP[-1], linewidths=0, zorder=4)
        gain = row.guess_type - row.guess_nothing
        raw.annotate(f"+{gain * 100:.0f} pts", (max(row.guess_type, row.guess_nothing), yy), xytext=(6, 0),
                     textcoords="offset points", va="center", fontsize=7.5, color=TEXT_2)
    raw.set_xlim(0, 1.08)
    _percent(raw.xaxis)
    _style(raw, "Top expert guessed right: ○ busiest expert, ● word type", "share guessed right")
    for ax, column, fmt, title in ((fixes, "type_fixes", "{:.0%}", "Errors the word type fixes"),
                                   (nmi, "type_nmi", "{:.2f}", "NMI(word type; top expert)")):
        values = per_model[column].to_numpy()
        ax.hlines(ys, 0, values, color="#e6e6e6", linewidth=2, zorder=1)
        ax.scatter(values, ys, s=45, color=colors, zorder=3, linewidths=0)
        for yy, v in zip(ys, values):
            ax.annotate(fmt.format(v), (v, yy), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=TEXT_2)
        ax.set_xlim(0, np.nanmax(values) * 1.35)
        if column == "type_fixes":
            _percent(ax.xaxis)
        _style(ax, title)
    for ax in axes:
        ax.grid(False, axis="y")
    raw.set_yticks(ys, [label for _, label in per_model.index], fontsize=8.5)
    raw.set_ylim(max(ys) + 0.7, -1.3)
    for g, start in starts.items():
        raw.annotate(g, (0, start - 0.65), xycoords=("axes fraction", "data"), fontsize=8.5, color=TEXT,
                     fontweight="bold", va="center", annotation_clip=False)
    bal = per_model.loc[[g.startswith("balancing") for g in groups]]
    gain = bal.guess_type - bal.guess_nothing
    _headline(fig, f"Balancing raises specialization on every measure: word type adds {gain.iloc[0] * 100:.0f} to "
                   f"{gain.iloc[-1] * 100:.0f} points, NMI {bal.type_nmi.iloc[0]:.2f} to {bal.type_nmi.iloc[-1]:.2f}",
              sub=f"Means over layers, seed 0. Raw accuracy from word type falls ({bal.guess_type.iloc[0]:.0%} to "
                  f"{bal.guess_type.iloc[-1]:.0%}) only because a collapsed layer gets the busiest expert right for free; "
                  "the gap and the NMI have no such default.", top=1 - 1.15 / (0.3 * y + 2.3), tight=False)
    fig.subplots_adjust(top=1 - 1.45 / (0.3 * y + 2.3), left=0.18, right=0.98, wspace=0.12)
    return fig
