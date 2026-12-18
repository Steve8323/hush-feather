"""Word decisions based on two-way context and multiple views of the same pixels.
A positive margin is an edit priority, not a probability of correctness.
"""

from math import log


def mean(x):
    return sum(x) / len(x) if x else None


def features(s, w, v):
    direct = []
    spans = []
    neighbors = []
    surprise = []
    for name in ("bert", "roberta"):
        tab = s["lm"].get(name, {})
        if v in tab and w in tab:
            direct.append(tab[v] - tab[w])
        p = s["lm"].get("span_" + name, {})
        if w not in p or v not in p:
            continue
        a, b = p[w], p[v]
        if a[0] and b[0]:
            spans.append(sum(b[0]) / len(b[0]) ** 0.5 - sum(a[0]) / len(a[0]) ** 0.5)
        if a[0] or b[0]:
            t = a[0] if w else b[0]
            if t:
                surprise.append(-sum(t) / len(t) ** 0.5)
        deltas = [sum(y) - sum(x) for x, y in zip(a[1:], b[1:]) if x and y]
        if deltas:
            neighbors.append(sum(deltas))

    def source(x):
        return (s["d"].get(x, 0), s["w"].get(x, 0), s["b"].get(x, 0), int(s["m"] == x))

    return dict(
        direct=mean(direct),
        span=mean(spans),
        side=mean(neighbors),
        surprise=mean(surprise),
        src=source(w),
        alt=source(v),
        n=len(direct),
    )


def edits(row):
    seq = row["anchor"].split()
    for i, s in enumerate(row["slots"]):
        w = seq[i // 2] if i % 2 else ""
        if not s.get("lm"):
            continue
        for v in sorted(set(s["lm"].get("span_bert", {})) - {w}):
            yield i, w, v, features(s, w, v)


def priority(w, v, f, mode="pocket", threshold=3.0, side=0.0, gaps=None):
    d, o, b, m = f["alt"]
    D, O, B, M = f["src"]
    l = f["direct"]
    n = f["side"] or 0.0
    if not w or not v:
        if gaps is None:
            return None
        if not (d >= 2 or o >= 2 or b >= 0.9):
            return None
        if f["surprise"] is None:
            return None
        confidence = (max(-6, min(6, 3 - f["surprise"]))) * (1 if v else -1)
        return n + 0.5 * confidence - gaps
    if mode == "pocket":
        return None if d < 2 or l is None else l - threshold
    if mode == "offset" and max(d, o) < 2:
        return None
    if mode == "view" and max(d, o) < 2 and b < 0.5 and not m:
        return None
    if mode == "multi" and d < 2:
        return None
    if mode != "offset" and l is None:
        l = f["span"]
    if l is None:
        return None
    cost = threshold
    if mode in ("soft", "timed"):
        if mode == "timed":
            b = m = B = M = 0
        support = d + o + 2 * b + m
        against = D + O + 2 * B + M
        if support == 0:
            return None
        cost += 1.3 * log((1 + against) / (1 + support)) - 1.0
    return l + side * n - max(0.5, cost)


def apply(row, candidates=None, **kw):
    chosen = []
    for i, w, v, f in edits(row) if candidates is None else candidates:
        score = priority(w, v, f, **kw)
        if score is not None and score > 0:
            chosen.append((score, i, v))
    words = row["anchor"].split()
    out = [""] * (2 * len(words) + 1)
    out[1::2] = words
    used = set()
    for gain, i, v in sorted(chosen, reverse=True):
        if i in used:
            continue
        out[i] = v
        used.update(range(i - 2, i + 3))
    return " ".join(x for x in out if x)
