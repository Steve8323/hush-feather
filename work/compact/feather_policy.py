"""Context correction from measured visual word support. No identity or transcript tables."""

from math import log
from reach_windows import _align
from reach_final import margin
from reach_rule import edits
from feather_alt import reduce

# floor, log evidence weight, neighboring context weight. Frozen before panel scoring.
SETTINGS = {"odds": (1.5, 0.95, 0.0), "guarded": (2.5, 0.65, 0.0), "neighbors": (1.75, 0.9, 0.35)}


def choose(row, other, mode):
    if mode == "expanded":
        return reduce(row, other, 1.0)
    floor, weight, side = SETTINGS[mode]
    words = row["anchor"].split()
    votes = [s["d"].get(w, 0) for s, w in zip(row["slots"][1::2], words, strict=True)]
    choices = []
    for i, w, v, f in edits(row):
        j = i // 2
        context = votes[max(0, j - 4) : j] + votes[j + 1 : j + 5]
        s = row["slots"][i]
        shape = s.get("shape", {}).get(v)
        if not w or not v:
            val = margin(w, v, f, shape, context)
        else:
            gain = f["direct"] if f["direct"] is not None else f["span"]
            if gain is None:
                continue
            if shape:
                d, n = shape
                gain += 0.75 * (1 - 2 * d / max(n, 1))

            def support(word, t):
                d, o, b, m = t
                # Average correlated view types before taking the likelihood ratio.
                return (
                    d / 11
                    + o / 5
                    + min(1.0, b / 3)
                    + min(1.0, s.get("more", {}).get(word, 0) / 3)
                    + 0.5 * m
                )

            a = support(v, f["alt"])
            b = support(w, f["src"])
            if a < 0.05:
                continue
            reliability = sum(context) / (11 * len(context)) if context else 0.0
            if a < 0.25 and reliability < 0.75:
                continue
            # An uncertain neighborhood weakens the evidence from text alone.
            val = (
                gain
                + side * max(-3.0, min(3.0, f["side"] or 0.0))
                - floor
                + weight * log((0.10 + a) / (0.10 + b))
            )
            val -= max(0.0, 0.85 - reliability) * 2.5
        if val is not None and val > 0:
            choices.append((val, i, v))
    out = [""] * len(row["slots"])
    out[1::2] = words
    used = set()
    for gain, i, v in sorted(choices, reverse=True):
        if i in used:
            continue
        out[i] = v
        used.update(range(i - 2, i + 3))
    text = []
    for i, (edited, alt) in enumerate(
        zip(_align(words, " ".join(out).split()), _align(words, other.split()), strict=True)
    ):
        w = (words[i // 2],) if i % 2 else ()
        if edited == w and bool(w) != bool(alt):
            edited = alt
        text.extend(edited)
    return " ".join(text)
