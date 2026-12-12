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

def plot_word_types(routing, types, layers=None):
    """One heatmap per layer: rows are experts, columns are word types, the number is the lift.

    Dark = the expert takes that word type far more than its usual share. Pale = average or less
    (a number near 0 means the expert almost never sees that word type).
    """
    layers = range(len(routing["num_experts"])) if layers is None else list(layers)
    tables = [lift_table(routing, types, layer) for layer in layers]
    fig, axes = plt.subplots(len(tables), 1, figsize=(12, 0.4 * sum(len(t) for t in tables) + 0.5 * len(tables)),
                             gridspec_kw=dict(height_ratios=[len(t) for t in tables], hspace=0.25), squeeze=False)
    for i, (ax, layer, table) in enumerate(zip(axes[:, 0], layers, tables)):
        values = table.to_numpy()
        image = ax.imshow(np.log2(np.clip(values, 1, 8)), cmap=PREFER_COLORS, vmin=0, vmax=3, aspect="auto")
        for (row, col), value in np.ndenumerate(values):
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if value > 3 else ("#0b0b0b" if value >= 1 else "#9a9994"))
        labels = expert_labels(routing, types, layer)
        ax.set_yticks(range(len(table)), [f"L{layer} expert {e}: {label}" for e, label in enumerate(labels)],
                      fontsize=8)
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=35, fontsize=8)
        if i == 0:  # Word types along the top of the first panel and the bottom of the last one.
            ax.tick_params(labeltop=True, labelbottom=len(tables) == 1)
            plt.setp(ax.get_xticklabels(), ha="left")
        elif i < len(tables) - 1:
            ax.tick_params(labelbottom=False)
        if i == len(tables) - 1:
            plt.setp(ax.get_xticklabels(), ha="right")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(image, ax=axes[:, 0], shrink=0.25, pad=0.01)
    bar.set_ticks([0, 1, 2, 3], labels=["≤1x", "2x", "4x", "8x"])
    bar.set_label("lift (how much more than its usual share)")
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
    """What breaks when each expert is knocked out (its tokens fall back to their next-best expert).

    loss_up_overall    increase in average next-token loss over all tokens
    loss_up_its_tokens increase on just the tokens that were routed to the expert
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
                             loss_up_its_tokens=delta[routed].mean(), breaks="   ".join(breaks.values())))
    table = pd.DataFrame(rows).style.hide().format("{:+.2f}", subset=["loss_up_overall", "loss_up_its_tokens"])
    table = table.bar(subset=["loss_up_overall"], color="#f5baba", vmin=0)
    return table.set_properties(subset=["breaks"], **{"text-align": "left"})


# ---------------------------------------------------------------------------- across runs

def layer_numbers(routing, types):
    """layer_summary's numbers as a plain DataFrame, one row per layer, plus:

    evenness     how evenly the layer spreads its top-k choices over its experts on these documents
                 (moe.dynamics.evenness: 1 = every expert equally often, 0 = always the same k experts)
    type_fixes   the share of wrong "guess: nothing" answers that knowing the word type fixes:
                 (guess from word type - guess nothing) / (1 - guess nothing). 0 = word type says nothing
                 about the expert; 1 = it tells you the expert every time. Comparable across expert counts.
    token_fixes  the same for knowing the token itself.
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


def plot_evenness_vs_specialization(table, group="group", label="label", title=None):
    """One dot per model: mean evenness over its layers (x) against the mean share of guessing errors
    that the word type fixes (y). Colored by `group` (at most 4 groups + gray for a group named
    'random routers'); each dot is labelled."""
    from moe.dynamics import CATEGORICAL, MUTED, TEXT_2, _style

    per_model = table.groupby([group, label], sort=False)[["evenness", "type_fixes"]].mean().reset_index()
    groups = list(dict.fromkeys(per_model[group]))
    palette = iter(CATEGORICAL)
    colors = {g: MUTED if g == "random routers" else next(palette) for g in groups}
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    placed = {}  # one label per position: a run that is in two groups is labelled once, with both names
    for g in groups:
        part = per_model[per_model[group] == g]
        ax.scatter(part.evenness, part.type_fixes, s=40, color=colors[g], label=g, zorder=3, linewidths=0)
        if g != "random routers" and len(part) > 1:
            ax.plot(part.evenness, part.type_fixes, color=colors[g], linewidth=0.8, alpha=0.5, zorder=2)
        for i, row in enumerate(part.itertuples()):
            key = (round(row.evenness, 4), round(row.type_fixes, 4))
            if key in placed:
                placed[key].set_text(placed[key].get_text() + " = " + getattr(row, label))
                continue
            placed[key] = ax.annotate(getattr(row, label), (row.evenness, row.type_fixes),
                                      xytext=(5, 4 if i % 2 == 0 else -11), textcoords="offset points",
                                      fontsize=7.5, color=colors[g])
    ax.set_ylim(bottom=0)
    ax.set_xlim(right=per_model.evenness.max() + 0.04)
    _style(ax, title or "Evenness and specialization, one dot per run",
           "evenness (1 = every expert used equally)", "share of guessing errors the word type fixes")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper left")
    fig.tight_layout()
    return fig
