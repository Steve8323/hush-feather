"""Chosen Pocket Plus decision. No speaker ID, topic tag or reference transcript."""

from reach_windows import _align
from reach_rule import edits, priority


def shapes(row, lex):
    """Reuse the existing word lookup. A longer-context forward pass is unnecessary."""
    from rapidfuzz.distance import Levenshtein as lev

    for j, w in enumerate(row["anchor"].split()):
        s = row["slots"][2 * j + 1]
        lm = s["lm"]
        shape = {}
        if w in lex:
            for v in sorted(lm["bert"].keys() & lm["roberta"].keys()):
                if w != v and v in lex:
                    shape[v] = [lev.distance(lex[w], lex[v]), max(len(lex[w]), len(lex[v]))]
        s["shape"] = shape


def mass(t):
    d, o, b, m = t
    return d + o + 2 * (b + m)


def margin(w, v, f, shape, context):
    if not w or not v:
        gain = priority(w, v, f, "view", gaps=4.0)
        delta = mass(f["alt"]) - mass(f["src"])
        if delta >= 2:
            gain = max(gain or 0, 1 + 0.25 * (delta - 2))
        return gain
    d, o, b, m = f["alt"]
    strong = max(d, o) >= 2 or b >= 0.5 or m
    if not strong and (not context or sum(context) < 0.90 * 11 * len(context)):
        return None
    score = f["direct"] if f["direct"] is not None else f["span"]
    if score is None:
        return None
    if shape:
        distance, n = shape
        score += 0.75 * (1 - 2 * distance / max(n, 1))
    return score - (3.0 if strong else 6.0)


def decide(row, other):
    words = row["anchor"].split()
    votes = [slot["d"].get(w, 0) for w, slot in zip(words, row["slots"][1::2], strict=True)]
    choices = []
    for i, w, v, f in edits(row):
        j = i // 2
        context = votes[max(0, j - 4) : j] + votes[j + 1 : j + 5]
        gain = margin(w, v, f, row["slots"][i].get("shape", {}).get(v), context)
        if gain is not None and gain > 0:
            choices.append((gain, i, v))
    out = [""] * (2 * len(words) + 1)
    out[1::2] = words
    used = set()
    for gain, i, v in sorted(choices, reverse=True):
        if i in used:
            continue
        out[i] = v
        used.update(range(i - 2, i + 3))
    # Let the lightly reflected visual vote resolve only untouched length changes.
    text = []
    for i, (edited, alternate) in enumerate(
        zip(_align(words, " ".join(out).split()), _align(words, other.split()), strict=True)
    ):
        w = (words[i // 2],) if i % 2 else ()
        if edited == w and bool(w) != bool(alternate):
            edited = alternate
        text.extend(edited)
    return " ".join(text)
