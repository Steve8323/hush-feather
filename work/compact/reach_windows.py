"""Collect timed word and gap alternatives for an existing short visual draft.

A window index counts at most once for each proposal, independent of how
many correlated readers produced it. Different proposals can both be
observed at the same index. Counts are evidence, not probabilities.
"""

from collections import defaultdict
from stitch_vote import _merge, _pick, _clean

try:
    from hush_consensus import _align
except ModuleNotFoundError:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[2] / "hush-one-base"))
    from hush_consensus import _align

# Same insertion order and arithmetic as the deployed short visual draft.
SHORT = dict(blend=0.25, usr=0.10, flare=0.30, short_check=0.20, short_usr=0.15)


def _timeline(readers, words):
    (length,) = {len(readers[k]["windows"]) for k in SHORT}
    windows = {(k, i): readers[k]["windows"][i] for i in range(length) for k in SHORT}
    columns = []
    for key, window in windows.items():
        _merge(columns, key, window, True)
    pivots = [(w, c) for c in columns if (w := _pick(c, windows, SHORT, True))]
    if [w for w, _ in pivots] != words:
        raise ValueError("The anchor must be the short visual consensus of these readers")
    return pivots


def _observe(counts, words, times, index, window, first, last):
    # Restrict edit alignment to this view. Do not align a short utterance
    # anywhere else in the minute just because the same phrase was repeated.
    a, b = window["start"], window["end"]
    ids = [i for i, t in enumerate(times) if a <= t < b]
    if not ids:
        return
    lo, hi = ids[0], ids[-1] + 1
    points = _clean(window["words"])
    if not points:
        return
    slots = _align(words[lo:hi], [w["word"] for w in points])
    spans = []
    exact = set()
    head = 0
    for j, tokens in enumerate(slots):
        here = points[head : head + len(tokens)]
        head += len(tokens)
        spans.append(here)
        if j % 2:
            i = lo + j // 2
            if tokens == (words[i],) and abs(times[i] - here[0]["mid"]) <= 0.6:
                exact.add(i)

    def safe(t):
        return (a == first or t >= a + 0.22) and (b == last or t < b - 0.22)

    for j, tokens in enumerate(slots):
        i = lo + j // 2
        target = 2 * lo + j
        # A deletion or insertion is credible only inside a bracket of
        # located words. At the ends only the true minute edge can stand
        # in for the missing bracket, never the edge of a sliding view.
        right = i + j % 2
        left_ok = (i == 0 and a == first) or i - 1 in exact or i - 2 in exact
        right_ok = (right == len(words) and b == last) or right in exact or right + 1 in exact
        if j % 2 and tokens:
            t = spans[j][0]["mid"]
            if abs(t - times[i]) > 0.65:
                continue
            if i not in exact and not (safe(t) and safe(times[i]) and (left_ok or right_ok)):
                continue
        else:
            if not (left_ok and right_ok) or len(tokens) > 2:
                continue
            if j % 2:
                if not safe(times[i]):
                    continue
            else:
                if (i and not safe(times[i - 1])) or (i < len(words) and not safe(times[i])):
                    continue
                if any(
                    not safe(p["mid"])
                    or (i and p["mid"] < times[i - 1] - 0.25)
                    or (i < len(words) and p["mid"] > times[i] + 0.25)
                    for p in spans[j]
                ):
                    continue
        counts[target][" ".join(tokens)].add(index)


def observations(raw, extra, anchor):
    """Return alternating gap/word dicts of uppercase spans to offset counts.

    Use the same raw and extra readings as pocket_inputs.minute and its
    unchanged 'anchor' value. An empty string is a deletion in a word slot
    and an empty gap in a gap slot. Empty gaps with no support have count 0.
    """
    readers = {**raw, **extra}
    words = anchor.upper().split()
    pivots = _timeline(readers, words)
    times = [col.t for _, col in pivots]
    counts = [defaultdict(set) for _ in range(2 * len(words) + 1)]
    for j in range(0, len(counts), 2):
        counts[j][""] = set()
    # The original path itself is evidence for its words. Do not give it
    # an extra vote on top of observations from those same offsets.
    for i, (w, c) in enumerate(pivots):
        counts[2 * i + 1][w] = {j for (_, j), t in c.evidence.items() if t["word"] == w}
    for stream in readers.values():
        windows = stream["windows"]
        if not windows:
            continue
        first = min(w["start"] for w in windows)
        last = max(w["end"] for w in windows)
        for index, w in enumerate(windows):
            _observe(counts, words, times, index, w, first, last)
    return [{k: len(offsets) for k, offsets in cell.items()} for cell in counts]
