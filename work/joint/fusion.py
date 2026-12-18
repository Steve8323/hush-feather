"""Two-reader word reconciliation. No training, alignment labels or Auto-AVSR bank."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decode"))
from pair import VIEWS, _usr, _cross, _flare, _merge, posterior


def _reverse(row, rev, ctc=0.08, dec=0.72, temp=1.6, views=VIEWS, form="mean"):
    result = []
    for v in views:
        beam = row[v]["beam"]
        candidates = []
        for h, q in zip(beam, rev[v], strict=True):
            if q is None:
                continue
            if not candidates:
                lead = q["n"]
            fl = h["logp"] if form == "sum" else h["score"] * beam[0]["n"]
            mul = lead / q["n"] if form == "length" else 1.0
            candidates.append((h["text"], fl + ctc * q["ctc"] + dec * q["decoder"] * mul))
        if candidates:
            txt, scores = zip(*candidates)
            part = zip(txt, posterior(scores, temp), strict=True)
        else:
            part = _flare(row, (v,))
        result.extend((t, p / len(views)) for t, p in part)
    return result


def _raw_cross(usr, row):
    qs = []
    for i, h in enumerate(usr):
        s = [row[v]["usr"][i] for v in VIEWS]
        if all(s):
            qs.append((h["text"], h["score"] + 0.8 * sum(x["logp"] for x in s) / len(s)))
    if not qs:
        return _usr(usr)
    txt, scores = zip(*qs)
    return list(zip(txt, posterior(scores, 1.6), strict=True))


def _unique(pool):
    # Max across equivalent strings, then renormalize.
    d = {}
    for txt, p in pool:
        key = " ".join(txt.upper().split())
        d[key] = max(d.get(key, 0.0), p)
    z = sum(d.values())
    return [(t, p / z) for t, p in d.items()]


def decode(usr, row, reverse):
    return _merge(_cross(usr, row), _reverse(row, reverse))
