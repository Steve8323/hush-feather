"""Project complete drafts, timed observations and reflected n-best lists onto one timeline."""

from collections import Counter
from math import exp
from reach_windows import observations, _timeline, _align


def posterior(words, times, rec):
    """Separate per-window mass. A wide beam is not many independent observations."""
    counts = [Counter() for _ in range(2 * len(words) + 1)]
    for win in rec["windows"]:
        left, right = win["start"], win["end"]
        active = [i for i, t in enumerate(times) if left <= t < right]
        if not active:
            continue
        lo, hi = active[0], active[-1] + 1
        alts = win["alternatives"]
        mass = [exp((z["score"] - alts[0]["score"]) * alts[0]["tokens"] / 1.25) for z in alts]
        total = sum(mass)
        for z, p in zip(alts, mass):
            if p < 0.01 * total:
                continue
            aligned = _align(words[lo:hi], z["text"].split())
            matching = {
                j // 2 for j, v in enumerate(aligned) if j % 2 and v == (words[lo + j // 2],)
            }
            for j, tokens in enumerate(aligned):
                i = lo + j // 2
                if len(tokens) > 2:
                    continue
                if not j % 2 and not tokens:
                    continue
                pos = times[i] if i < len(times) else times[-1]
                if left > 0 and pos < left + 0.3 or right < 60 and pos >= right - 0.3:
                    continue
                # Avoid guesses that are displaced to a different part of this window.
                if len(tokens) != 1 or not j % 2:
                    if j // 2 - 1 not in matching or j // 2 + j % 2 not in matching:
                        continue
                elif j // 2 not in matching and not matching.intersection(
                    [j // 2 - 2, j // 2 - 1, j // 2 + 1, j // 2 + 2]
                ):
                    continue
                counts[2 * lo + j][" ".join(tokens)] += p / total
    return [{k: round(v, 4) for k, v in row.items() if v >= 0.04} for row in counts]


def evidence(raw, extra, inputs, mirror=None):
    words = inputs["anchor"].split()
    offsets = observations(raw, extra, inputs["anchor"])
    drafts = [_align(words, v.split()) for name, v in inputs.items() if name != "anchor"]
    counts = [Counter(" ".join(x) for x in col if len(x) <= 2) for col in zip(*drafts)]
    beam = [{} for _ in offsets]
    top = [None for _ in offsets]
    if mirror is not None:
        times = [col.t for w, col in _timeline({**raw, **extra}, words)]
        beam = posterior(words, times, mirror)
        top = [" ".join(x) for x in _align(words, mirror["vote"].split())]
    assert len(counts) == len(offsets) == len(beam) == len(top)
    return dict(
        anchor=inputs["anchor"],
        slots=[dict(d=dict(d), w=w, b=b, m=m) for d, w, b, m in zip(counts, offsets, beam, top)],
    )
