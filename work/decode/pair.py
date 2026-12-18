"""Inference from scored hypotheses. No transcripts or Auto-AVSR inputs."""

from math import fsum
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hush-one-base"))
from hush_consensus import posterior, reconcile

VIEWS = ("stock", "encoder", "mirror")


def _flare(row, views=VIEWS, temp=1.0, raw=False):
    pool = []
    for view in views:
        beam = row[view]["beam"]
        scores = [h["logp"] if raw else h["score"] * beam[0]["n"] for h in beam]
        pool.extend(
            (h["text"], p / len(views)) for h, p in zip(beam, posterior(scores, temp), strict=True)
        )
    return pool


def _usr(usr):
    return [
        (h["text"], p) for h, p in zip(usr, posterior([h["score"] for h in usr], 1.25), strict=True)
    ]


def _cross(usr, row, views=VIEWS):
    candidates = []
    for i, h in enumerate(usr):
        scores = [row[v]["usr"][i] for v in views]
        if any(x is None for x in scores):
            continue
        if not candidates:
            scale = scores[0]["n"]
        bonus = fsum(x["score"] for x in scores) * scale / len(scores)
        candidates.append((h["text"], h["score"] + 0.8 * bonus))
    if not candidates:
        return _usr(usr)
    texts, scores = zip(*candidates)
    return list(zip(texts, posterior(scores, 1.6), strict=True))


def _merge(*lists, veto=False):
    text, weights, groups = zip(*[(t, p, i) for i, pool in enumerate(lists) for t, p in pool])
    return reconcile(text, weights, groups if veto else None)
