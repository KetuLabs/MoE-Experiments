"""Knowledge and reasoning probes for TinyStories-sized models, and loss by position in the story.

Every probe is a prompt with two endings, one right and one wrong:

    "Tom had a ball. Tom gave the ball to Sue. Now the ball belongs to"   -> " Sue" (right) / " Tom" (wrong)

The model gets it right when it gives the right ending the higher total log-probability. Nothing is
generated and nothing is judged, so the score is exact and deterministic.

Categories (CATEGORIES says which group each belongs to):
    knowledge  facts      simple world facts, animal sounds, colours
    reasoning  who        tracking who has or did what
               recall     repeating a made-up name from earlier in the story
               cause      how a character feels after something good or bad happens
               negation   the same, but the feeling hinges on "not"
               agreement  was/were agreeing with a noun across a gap ("The dogs that the boy saw ... were")
               order      which of two things happened first or last

Every reasoning item has a mirror image that swaps the right and the wrong ending (Tom<->Sue, happy<->sad,
was<->were, ...), so a model that just prefers one ending scores 50%, not more. Knowledge items are
mirrored where the facts allow it (hot/cold, eyes/ears, ...).

Loss by position: the test loss of tokens grouped by their position in the story (0-31, 32-63, ...).
How much lower it is late in a story than early on shows how much the model gains from context.

    python -m moe.probes runs/<run> [runs/<run> ...]     # writes runs/<run>/probes.json
"""

import argparse
import json
import math
import os
import random
from collections import Counter

import torch
import torch.nn.functional as F

CATEGORIES = {"facts": "knowledge", "who": "reasoning", "recall": "reasoning", "cause": "reasoning",
              "negation": "reasoning", "agreement": "reasoning", "order": "reasoning"}
MAX_PER_CATEGORY = 200     # items per category (mirror pairs kept together)
POSITION_BUCKET = 32       # tokens per bucket in loss_by_position
CHUNK = 4096               # rows of logits at a time in loss_by_position
PROBE_SEED = 0

NAMES = ["Tom", "Sue", "Ben", "Lily", "Max", "Mia", "Sam", "Anna", "Tim", "Sara"]
OBJECTS = ["ball", "doll", "kite", "book", "hat", "toy car", "red box", "cookie"]
NONCE = ["Zib", "Pof", "Kav", "Wex", "Dral", "Fipo", "Snor", "Gub", "Tiv", "Lom", "Quen", "Bix"]
ANIMALS = ["dog", "cat", "bird", "frog", "bunny", "fox"]


# ---------------------------------------------------------------------------------------------------
# Items


def _pair(category, prompt, right, wrong):
    """One probe item. Endings get a leading space, so they start a new token after the prompt."""
    return {"category": category, "prompt": prompt, "right": " " + right, "wrong": " " + wrong}


def _two_names(rng, count):
    """Unordered name pairs (the mirror supplies the other order)."""
    pairs = [(a, b) for i, a in enumerate(NAMES) for b in NAMES[i + 1:]]
    rng.shuffle(pairs)
    return pairs[:count]


def _names_items(category, templates, rng, pairs=40):
    """Every template with names (a, b) and with (b, a): each name is right as often as it is wrong."""
    groups = []
    for a, b in _two_names(rng, pairs):
        obj = rng.choice(OBJECTS)
        for template, answer in templates:
            group = []
            for x, y in ((a, b), (b, a)):
                prompt = template.format(a=x, b=y, obj=obj)
                right, wrong = (y, x) if answer == "b" else (x, y)
                group.append(_pair(category, prompt, right, wrong))
            groups.append(group)
    return groups


WHO_TEMPLATES = [
    ("{a} had a {obj}. {a} gave the {obj} to {b}. Now the {obj} belongs to", "b"),
    ("{a} lost a {obj} in the park. {b} found the {obj} and gave it back to", "a"),
    ("{a} was hungry, but {b} was not. Mom gave a cookie to the one who was hungry. Mom gave it to", "a"),
    ("{a} and {b} played with a {obj}. {a} had to go home, so the {obj} stayed with", "b"),
    ("{a} was sad. {b} gave {a} a hug. The one who got a hug was", "a"),
]

RECALL_TEMPLATES = [
    "Once upon a time, there was a little {animal} named {x}. {x} liked to play in the sun. One day, the "
    "{animal} met a bird. The bird asked, \"What is your name?\" The {animal} said, \"My name is",
    "There was a big tree in a town called {x}. Everyone in {x} loved the tree. The tree lived in the town of",
    "{name} had a toy {animal}. {name} called the toy {x}. Every night, {name} hugged the toy and said, "
    "\"Good night,",
]


def recall_items(rng):
    groups = []
    pairs = [(x, y) for i, x in enumerate(NONCE) for y in NONCE[i + 1:]]   # unordered; the mirror swaps them
    rng.shuffle(pairs)
    for x, y in pairs[:40]:
        animal, name = rng.choice(ANIMALS), rng.choice(NAMES)
        for template in RECALL_TEMPLATES:
            # Mirror: the story names y instead, so y becomes the right answer and x the wrong one.
            groups.append([_pair("recall", template.format(x=x, animal=animal, name=name), x, y),
                           _pair("recall", template.format(x=y, animal=animal, name=name), y, x)])
    return groups


GOOD_EVENTS = ["got a new puppy", "won the race at school", "got a big cake on a birthday", "found a lost toy",
               "made a new friend at the park", "got a shiny new bike"]
BAD_EVENTS = ["broke a favorite toy", "lost a ball in the river", "fell down and got hurt",
              "dropped an ice cream on the ground", "could not find a best friend", "saw the kite tear in the wind"]


def cause_items(rng):
    groups = []
    for name in NAMES:
        for good, bad in zip(GOOD_EVENTS, BAD_EVENTS):
            groups.append([_pair("cause", f"{name} {good}. {name} felt very", "happy", "sad"),
                           _pair("cause", f"{name} {bad}. {name} felt very", "sad", "happy")])
    return groups


THINGS = [("the rain", "it started to rain"), ("big dogs", "a big dog came by"),
          ("carrots", "Mom made carrots for dinner"), ("the snow", "it started to snow"),
          ("bugs", "a bug landed on the table"), ("the sea", "the family went to the sea"),
          ("loud music", "the music got very loud"), ("the dark", "the lights went out")]


def negation_items(rng):
    groups = []
    for name in NAMES:
        for thing, event in THINGS:
            groups.append([
                _pair("negation", f"{name} did not like {thing}. One day, {event}. {name} felt", "sad", "happy"),
                _pair("negation", f"{name} liked {thing} a lot. One day, {event}. {name} felt", "happy", "sad"),
            ])
    return groups


NOUNS = [("dog", "dogs"), ("cat", "cats"), ("bird", "birds"), ("girl", "girls"), ("boy", "boys"),
         ("frog", "frogs"), ("duck", "ducks"), ("friend", "friends")]
AGREEMENT_TEMPLATES = [
    ("The {subject} that the {other} saw in the park", "was", "were"),
    ("The {subject} near the big {other}", "is", "are"),
    ("The {subject} with the little {other}", "was", "were"),
]


def agreement_items(rng):
    groups = []
    for i, (one, many) in enumerate(NOUNS):
        for other_one, other_many in NOUNS[i + 1:]:
            for template, singular, plural in AGREEMENT_TEMPLATES:
                # Subject and the noun in the gap always differ in number, so the nearest noun misleads.
                groups.append([
                    _pair("agreement", template.format(subject=one, other=other_many), singular, plural),
                    _pair("agreement", template.format(subject=many, other=other_one), plural, singular),
                ])
    return groups


FOODS = ["cake", "cookie", "banana", "carrot", "sandwich", "pear", "pie", "muffin"]


def order_items(rng):
    groups = []
    pairs = [(f, g) for f in FOODS for g in FOODS if f != g]
    rng.shuffle(pairs)
    for f, g in pairs:
        name = rng.choice(NAMES)
        story = f"First, {name} ate a {f}. Then, {name} ate a {g}."
        groups.append([_pair("order", f"{story} The last thing {name} ate was a", g, f),
                       _pair("order", f"{story} The first thing {name} ate was a", f, g)])
    return groups


SOUNDS = [("dog", "woof"), ("cat", "meow"), ("cow", "moo"), ("duck", "quack"), ("sheep", "baa"), ("lion", "roar")]
COLOURS = [("banana", "yellow"), ("grass", "green"), ("sky", "blue"), ("snow", "white"), ("strawberry", "red"),
           ("crow", "black")]
FACT_PAIRS = [
    # Each pair is mirrored: the right answer of one is the wrong answer of the other.
    (("The sun is very", "hot", "cold"), ("Ice is very", "cold", "hot")),
    (("We see with our", "eyes", "ears"), ("We hear with our", "ears", "eyes")),
    (("A baby cat is called a", "kitten", "puppy"), ("A baby dog is called a", "puppy", "kitten")),
    (("In summer, the weather is", "hot", "cold"), ("In winter, the weather is", "cold", "hot")),
    (("At night, the sky is", "dark", "bright"), ("At noon, the sky is", "bright", "dark")),
    (("Fish live in the", "water", "sky"), ("Birds fly in the", "sky", "water")),
    (("After it rains, the grass is", "wet", "dry"), ("After a hot sunny day, the sand is", "dry", "wet")),
    (("Bees make", "honey", "milk"), ("Cows give us", "milk", "honey")),
    (("We sleep in a", "bed", "car"), ("Dad drives a", "car", "bed")),
    (("You eat soup with a", "spoon", "hat"), ("On a cold day, you wear a", "hat", "spoon")),
]


def facts_items(rng):
    groups = [[_pair("facts", *first), _pair("facts", *second)] for first, second in FACT_PAIRS]
    # Animal sounds and colours: each wrong answer is the next one's right answer, so every word is
    # right once and wrong once.
    for table, template in ((SOUNDS, "The {} says"), (COLOURS, "The colour of the {} is")):
        n = len(table)
        groups.append([_pair("facts", template.format(thing), answer, table[(i + 1) % n][1])
                       for i, (thing, answer) in enumerate(table)])
    return groups


def build_items(max_per_category=MAX_PER_CATEGORY, seed=PROBE_SEED):
    """Every probe item: dicts with category, prompt, right, wrong. Deterministic for a seed.

    Items come in mirror groups; groups are sampled whole, so a category stays balanced.
    """
    rng = random.Random(seed)
    builders = {"facts": facts_items, "who": lambda r: _names_items("who", WHO_TEMPLATES, r),
                "recall": recall_items, "cause": cause_items, "negation": negation_items,
                "agreement": agreement_items, "order": order_items}
    items = []
    for category, build in builders.items():
        groups = build(rng)
        rng.shuffle(groups)
        kept, count = [], 0
        for group in groups:
            if count + len(group) > max_per_category:
                break
            kept.append(group)
            count += len(group)
        items.extend(item for group in kept for item in group)
    return items


def balance(items):
    """Per category: Counter of right endings minus Counter of wrong endings (empty = perfectly mirrored)."""
    out = {}
    for category in CATEGORIES:
        right = Counter(i["right"] for i in items if i["category"] == category)
        wrong = Counter(i["wrong"] for i in items if i["category"] == category)
        out[category] = (right - wrong) + (wrong - right)
    return out


# ---------------------------------------------------------------------------------------------------
# Scoring


def _hidden(model, ids, mask):
    """Last hidden states, (B, T, C). Logits are computed only where needed: the full (B, T, vocab)
    tensor would be gigabytes for a batch of stories (vocab = 50,257)."""
    return model.transformer(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state


def _logits(model, hidden):
    return hidden.float() @ model.lm_head.weight.float().T


@torch.no_grad()
def continuation_logprobs(model, rows, pad_id, device, batch_size=64):
    """Total log-probability of each continuation given its prompt.

    rows: list of (prompt_ids, continuation_ids). Sequences are right-padded, so padding never changes
    a real token's prediction. Returns a list of floats (float32 log-softmax, summed in float64).
    """
    model.eval()
    out = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        length = max(len(p) + len(c) for p, c in chunk)
        ids = torch.full((len(chunk), length), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), length), dtype=torch.long)
        for i, (prompt, cont) in enumerate(chunk):
            seq = list(prompt) + list(cont)
            ids[i, :len(seq)] = torch.tensor(seq)
            mask[i, :len(seq)] = 1
        ids, mask = ids.to(device), mask.to(device)
        hidden = _hidden(model, ids, mask)
        for i, (prompt, cont) in enumerate(chunk):
            # Position t predicts token t + 1: the continuation is predicted from len(prompt) - 1 on.
            positions = torch.arange(len(prompt) - 1, len(prompt) + len(cont) - 1, device=device)
            logprobs = F.log_softmax(_logits(model, hidden[i, positions]), dim=-1)
            targets = ids[i, len(prompt):len(prompt) + len(cont)]
            out.append(float(logprobs.gather(1, targets[:, None]).cpu().double().sum()))
    return out


def score_items(model, tokenizer, items, device, batch_size=64):
    """Each item with logp_right, logp_wrong, margin and correct added."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows = []
    for item in items:
        prompt = tokenizer(item["prompt"]).input_ids
        rows.append((prompt, tokenizer(item["right"]).input_ids))
        rows.append((prompt, tokenizer(item["wrong"]).input_ids))
    logps = continuation_logprobs(model, rows, pad_id, device, batch_size)
    scored = []
    for item, right, wrong in zip(items, logps[0::2], logps[1::2]):
        scored.append({**item, "logp_right": right, "logp_wrong": wrong, "margin": right - wrong,
                       "correct": right > wrong})
    return scored


def summarize(scored):
    """Accuracy per category (with its standard error) and the mean accuracy of each group."""
    categories = {}
    for category in CATEGORIES:
        rows = [s for s in scored if s["category"] == category]
        if not rows:
            continue
        accuracy = sum(s["correct"] for s in rows) / len(rows)
        categories[category] = {
            "group": CATEGORIES[category], "n": len(rows), "accuracy": accuracy,
            "stderr": math.sqrt(accuracy * (1 - accuracy) / len(rows)),
            "mean_margin": sum(s["margin"] for s in rows) / len(rows),
        }
    groups = {}
    for group in sorted(set(CATEGORIES.values())):
        values = [c["accuracy"] for c in categories.values() if c["group"] == group]
        if values:
            groups[group] = sum(values) / len(values)
    return {"categories": categories, "groups": groups}


@torch.no_grad()
def loss_by_position(model, loader, device, bucket=POSITION_BUCKET, max_batches=None):
    """Next-token test loss grouped by the predicted token's position in the story.

    Returns a list of {"start", "end", "loss", "tokens"} (end exclusive). The token-weighted mean over
    the buckets equals the loader's overall loss as runner.score computes it.
    """
    model.to(device)
    model.eval()
    sums, counts = {}, {}
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"][:, 1:].to(device)                    # target of position t is token t + 1
        scored = labels != -100
        hidden = _hidden(model, ids, mask)[:, :-1][scored]             # (N, C), real targets only
        targets = labels[scored]
        positions = torch.arange(1, ids.shape[1], device=device).expand_as(labels)[scored]
        values = torch.cat([F.cross_entropy(_logits(model, hidden[i:i + CHUNK]), targets[i:i + CHUNK],
                                            reduction="none").cpu().double()
                            for i in range(0, len(targets), CHUNK)])
        which = (positions // bucket).cpu()
        for index in which.unique().tolist():
            picked = which == index
            sums[index] = sums.get(index, 0.0) + float(values[picked].sum())
            counts[index] = counts.get(index, 0) + int(picked.sum())
    return [{"start": i * bucket, "end": (i + 1) * bucket, "loss": sums[i] / counts[i], "tokens": counts[i]}
            for i in sorted(sums)]


# ---------------------------------------------------------------------------------------------------
# Runs


def probe_model(model, tokenizer, device, test_loader=None, max_batches=None, batch_size=64):
    """Probe scores for a loaded model (and loss by position, given the test loader)."""
    from moe.model import Mixture

    model.to(device)
    for module in model.modules():          # always score with the PyTorch experts
        if isinstance(module, Mixture):
            module.use_triton = False
    # run.py compiles the transformer body on CUDA; the probes' many short shapes would make it recompile
    # again and again, so run uncompiled (as moe.models.generate does).
    with torch.compiler.set_stance("force_eager"):
        scored = score_items(model, tokenizer, build_items(), device, batch_size)
        result = {**summarize(scored), "probe_seed": PROBE_SEED, "max_per_category": MAX_PER_CATEGORY}
        if test_loader is not None:
            result["loss_by_position"] = loss_by_position(model, test_loader, device, max_batches=max_batches)
    result["items"] = [{key: s[key] for key in ("category", "prompt", "right", "wrong", "margin", "correct")}
                       for s in scored]
    return result


def save(result, run_dir):
    with open(os.path.join(run_dir, "probes.json"), "w") as f:
        json.dump(result, f, indent=1)


def probe_run(run_dir, device=None, context=True, max_batches=None, batch_size=64):
    """Score a finished run.py run (its best checkpoint) and write run_dir/probes.json."""
    from moe.dataset import loaders_for
    from moe.models import get_device, load_run

    device = device or get_device()
    model, tokenizer, cfg = load_run(run_dir)
    test_loader = loaders_for(cfg, tokenizer)[2] if context else None
    result = {"run": os.path.basename(os.path.normpath(run_dir)),
              **probe_model(model, tokenizer, device, test_loader, max_batches, batch_size)}
    save(result, run_dir)
    return result


def main():
    parser = argparse.ArgumentParser(description="Score finished runs on the knowledge and reasoning probes.")
    parser.add_argument("runs", nargs="+", help="run folders (runs/<name>)")
    parser.add_argument("--no-context", action="store_true", help="skip loss by position (needs the tokenized data)")
    parser.add_argument("--max-batches", type=int, default=None, help="test batches for loss by position")
    args = parser.parse_args()
    for run_dir in args.runs:
        result = probe_run(run_dir, context=not args.no_context, max_batches=args.max_batches)
        line = "  ".join(f"{c} {v['accuracy']:.0%}" for c, v in result["categories"].items())
        print(f"{result['run']}: knowledge {result['groups'].get('knowledge', float('nan')):.0%}, "
              f"reasoning {result['groups'].get('reasoning', float('nan')):.0%}  ({line})", flush=True)


if __name__ == "__main__":
    main()
