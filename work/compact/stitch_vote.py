"""Time-aware overlap vote for lip-reading windows. No model or references.

Align whole windows to a shared word graph. Every reading can propose new
words. Let independent time offsets support weakly corroborated words from
the more literal FLARE reader. Timing, word identity, and ordering all
constrain alignments, even where one model skips a clause.

A reading is a {start,end,words:[{word,mid}]} mapping, in seconds.
Input is the raw per-minute reader dictionary produced by minute_gpu.py.
"""

from collections import Counter
from statistics import median


def _clean(words):
    """Drop long periodic decoder runs from THAT reading only.

    Keep ordinary repetitions and stutters. Other offsets can still supply
    any or all of the span. No speaker, language, or phrase blacklist.
    """
    seq = [x["word"] for x in words]
    bad = set()
    for p in range(1, len(seq) // 3 + 1):
        i = 0
        while i + 3 * p <= len(seq):
            if seq[i : i + 3 * p] != 3 * seq[i : i + p]:
                i += 1
                continue
            j = i + 3 * p
            while j < len(seq) and seq[j] == seq[j - p]:
                j += 1
            if j - i >= 5:
                bad.update(range(i, j))
            i = j
    return [w for i, w in enumerate(words) if i not in bad]


class _Column:
    def __init__(self):
        self.evidence = {}
        self.tokens = Counter()

    def add(self, key, word):
        self.evidence[key] = word
        self.tokens[word["word"]] += 1
        self.t = median(w["mid"] for w in self.evidence.values())


def _merge(cols, key, window, clean):
    words = _clean(window["words"]) if clean else window["words"]
    if not words:
        return
    start = next((i for i, c in enumerate(cols) if c.t >= window["start"] - 0.8), len(cols))
    stop = (
        next(
            (i for i in range(len(cols) - 1, start - 1, -1) if cols[i].t <= window["end"] + 0.8),
            start - 1,
        )
        + 1
    )
    pool = cols[start:stop]
    n, m = len(pool), len(words)
    # Max-weight monotone matching. An unpaired new word opens a new slot.
    # Align a near-synchronous substitution, but do not force two unrelated
    # sequences into the same column just because their lengths match.
    prev = [0.0] * (m + 1)
    steps = []
    for c in pool:
        step = bytearray(m + 1)
        row = [0.0]
        for j, w in enumerate(words, 1):
            dt = abs(c.t - w["mid"])
            agreement = c.tokens[w["word"]] / len(c.evidence)
            reward = 1 + 2 * agreement - 2.5 * dt
            if dt > 0.8:
                reward = -1
            match = prev[j - 1] + reward
            if match > prev[j] and match > row[-1]:
                row.append(match)
                step[j] = 2
            elif prev[j] > row[-1] or (prev[j] == row[-1] and c.t >= w["mid"]):
                row.append(prev[j])
            else:
                row.append(row[-1])
                step[j] = 1
        prev = row
        steps.append(step)
    out = []
    i, j = n, m
    while i or j:
        action = steps[i - 1][j] if i and j else int(not i)
        if action != 1:
            i -= 1
            col = pool[i]
        else:
            col = _Column()
        if action != 0:
            j -= 1
            col.add(key, words[j])
        out.append(col)
    cols[start:stop] = reversed(out)


def _pick(col, windows, weights, restore):
    score, weight = Counter(), Counter()
    literal = Counter()
    for key, window in windows.items():
        reader, index = key
        w = col.evidence.get(key)
        edge = min(col.t - window["start"], window["end"] - col.t)
        if edge < 0 and w is None:
            continue
        # The overlapping view's edge has less context.
        strength = 0.35 + 0.65 * min(1.0, max(0.0, edge) / 1.5)
        weight[reader] += strength
        if w is not None:
            score[w["word"]] += strength * weights[reader]
            if reader == "flare":
                literal[w["word"]] += 1
    total = sum(weight[r] * mass for r, mass in weights.items())
    word, votes = score.most_common(1)[0]
    # Prefer a weakly corroborated insertion to an empty slot when
    # the literal reader reproduces it at least three times independently
    # of the window offset. These offsets are correlated, not new speakers.
    resolved = sum(score.values()) >= 0.5 * total
    rescue = restore and literal[word] >= 3 and votes >= 0.30 * total
    return word if resolved or rescue else None


def stitch(row, weights=None, *, clean=True, restore=True):
    """Return one uppercase visual draft; no additional reader or editor."""
    if weights is None:
        weights = dict(blend=0.4, flare=0.4, usr=0.2)
    (length,) = {len(row[k]["windows"]) for k in weights}
    windows = {(r, i): row[r]["windows"][i] for i in range(length) for r in weights}
    cols = []
    for key, w in windows.items():
        _merge(cols, key, w, clean)
    return " ".join(filter(None, (_pick(c, windows, weights, restore) for c in cols)))
