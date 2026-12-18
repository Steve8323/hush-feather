"""Reconcile native and reciprocal probabilities without a language model or data lookup."""

from pathlib import Path
import sys
from math import fsum

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / x) for x in ("joint", "decode")]
import pair
from hush_consensus import posterior, reconcile


def mass(
    usr, row, reverse, views=pair.VIEWS, temp=1.0, weight=0.5, ratio=0.5, raw=0.0, strength=0.8
):
    u = [(h["text"], p) for h, p in zip(usr, posterior([h["score"] for h in usr], 1.25 * temp))]
    f = []
    for v in views:
        beam = row[v]["beam"]
        logits = [h["score"] * ((1 - raw) * beam[0]["n"] + raw * h["n"]) for h in beam]
        f.extend((h["text"], p / len(views)) for h, p in zip(beam, posterior(logits, temp)))
    cu = []
    for i, h in enumerate(usr):
        scores = [row[v]["usr"][i] for v in views]
        if all(scores):
            if not cu:
                scale = scores[0]["n"]
            extra = fsum(s["score"] * ((1 - raw) * scale + raw * s["n"]) for s in scores) / len(
                scores
            )
            cu.append((h["text"], h["score"] + strength * extra))
    c = (
        list(zip((t for t, s in cu), posterior([s for t, s in cu], (1 + strength * 0.75) * temp)))
        if cu
        else u
    )
    r = []
    for v in views:
        beam = row[v]["beam"]
        cr = []
        for h, score in zip(beam, reverse[v], strict=True):
            if score is None:
                continue
            logits = h["score"] * ((1 - raw) * beam[0]["n"] + raw * h["n"])
            cr.append(
                (h["text"], logits + strength * (0.9 * score["decoder"] + 0.1 * score["ctc"]))
            )
        if cr:
            prob = posterior([s for t, s in cr], (1 + strength * 0.75) * temp)
            r.extend((h[0], p / len(views)) for h, p in zip(cr, prob))
        else:
            r.extend((t, p / len(views)) for t, p in pair._flare(row, views=(v,), temp=temp))
    return [
        (t, p * m)
        for bank, m in (
            (c, weight * ratio),
            (r, weight * (1 - ratio)),
            (u, (1 - weight) * ratio),
            (f, (1 - weight) * (1 - ratio)),
        )
        for t, p in bank
        if m
    ]


def merge(pool):
    texts, weights = zip(*pool)
    return reconcile(texts, weights)
