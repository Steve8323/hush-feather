"""Recover alternatives from the visual beams before the context pass."""

from reach_evidence import posterior
from reach_windows import _timeline
from reach_final import decide
from collections import Counter
from copy import deepcopy


def bank(hyps, clock, usr=False):
    """Keep one distribution per time window. USR scores already sum log probabilities."""
    return dict(
        start=clock["start"],
        end=clock["end"],
        alternatives=[
            dict(
                text=h["text"].upper().replace("’", "'"),
                tokens=1 if usr else h["n"],
                score=h["score"],
            )
            for h in hyps
        ],
    )


def extra(raw, longs, row):
    words = row["anchor"].split()
    times = [col.t for _, col in _timeline({**raw, **longs}, words)]
    add = [Counter() for _ in row["slots"]]
    for branch, scale in [
        (raw["usr"], 0.25),
        (raw["flare"], 0.25),
        (longs["long_face"], 0.25),
        (longs["short_face"], 0.25),
    ]:
        rec = dict(windows=[w.pop("bank") for w in branch["windows"]])
        for a, p in zip(add, posterior(words, times, rec), strict=True):
            for w, mass in p.items():
                if w and len(w.split()) == 1:
                    a[w] += scale * mass
    return [{k: round(v, 5) for k, v in a.items() if v >= 0.055} for a in add]


def enrich(row, add):
    # Restrict new evidence to word substitutions. Do not strengthen or weaken gaps.
    expanded = deepcopy(row)
    for i, a in enumerate(add):
        if i % 2:
            s = expanded["slots"][i]
            s["orig"] = dict(s["b"])
            s["more"] = a
            for v in a:
                s["b"].setdefault(v, 0.0)
    return expanded


def reduce(row, other, strength):
    enriched = deepcopy(row)
    words = enriched["anchor"].split()
    for i, w in enumerate(words):
        s = enriched["slots"][2 * i + 1]
        # Extra reader paths are correlated. For substitutions take the larger
        # support, never add all their masses to the mirror vote.
        b = s["b"] = dict(s["orig"])
        prior = set(s["d"]) | set(s["w"]) | set(b) | {s["m"], w}
        for v, m in s["more"].items():
            if v != w and strength:
                b[v] = max(b.get(v, 0.0), strength * m)
        if not strength:
            for k in ["span_bert", "span_roberta"]:
                if k in s["lm"]:
                    s["lm"][k] = {v: x for v, x in s["lm"][k].items() if v in prior}
    return decide(enriched, other)
