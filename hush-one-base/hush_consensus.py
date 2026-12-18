"""Word reconciliation using only visual hypotheses and their relative weights.

Pass nonnegative posterior weights, or call posterior() on comparable log scores.
When groups are given each encoder receives equal total influence, independently
of how many beams it returned. An empty string votes for silence. Omit failed
decodes entirely. Output uses words from the inputs, without text correction.
"""

from collections import Counter, defaultdict
from math import exp, fsum, isfinite

try:
    from rapidfuzz.distance.Levenshtein import distance as _distance
except ImportError:  # Also usable as a standalone standard-library script.

    def _distance(a, b):
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, row = row, [i]
            for j, y in enumerate(b, 1):
                row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        return row[-1]


def posterior(scores, temperature=1.0):
    """Normalize log scores within one encoder. Higher scores are better."""
    scores = list(map(float, scores))
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected a finite positive temperature")
    if not scores or any(not isfinite(x) and x != -float("inf") for x in scores):
        raise ValueError("Expected log scores")
    top = max(scores)
    if not isfinite(top):
        raise ValueError("All observations have zero mass")
    values = [exp((s - top) / temperature) for s in scores]
    total = fsum(values)
    return [x / total for x in values]


def _rows(texts, weights, groups):
    n = len(texts)
    weights = [1.0] * n if weights is None else list(map(float, weights))
    groups = [None] * n if groups is None else list(groups)
    if len(weights) != n or len(groups) != n:
        raise ValueError("Provide one weight and group per hypothesis")
    if any(p < 0 or not isfinite(p) for p in weights):
        raise ValueError("Weights must be finite and nonnegative")
    totals = defaultdict(float)
    for p, group in zip(weights, groups):
        if p:
            totals[group] += p
    if not totals or not all(map(isfinite, totals.values())):
        raise ValueError("Expected positive finite total mass")

    mass, sources, display = defaultdict(float), defaultdict(set), {}
    for text, weight, group in zip(texts, weights, groups):
        if not weight:
            continue
        words = text.split()
        seq = tuple(word.replace("’", "'").casefold() for word in words)
        p = weight / totals[group] / len(totals)
        mass[seq] += p
        sources[seq].add(group)
        if seq not in display or p > display[seq][0]:
            display[seq] = p, words
    return mass, sources, display, min(2, len(totals))


def _align(anchor, other):
    """Alternating gaps and words. Keep contiguous insertions as a single run.

    Break shortest-edit ties by maximizing the number of exact word matches.
    A cost is encoded as edits * radix minus matches. The radix is strictly
    larger than every possible match count.
    """
    n, m = len(anchor), len(other)
    gaps = [()] * (2 * n + 1)
    radix = min(n, m) + 1
    dp = [[j * radix for j in range(m + 1)]]
    for i, x in enumerate(anchor, 1):
        prev = dp[-1]
        row = [i * radix]
        for j, y in enumerate(other, 1):
            row.append(
                min(
                    prev[j - 1] + (-1 if x == y else radix),
                    prev[j] + radix,
                    row[-1] + radix,
                )
            )
        dp.append(row)
    i, j = n, m
    while i or j:
        cost = dp[i][j]
        if i and j and cost == dp[i - 1][j - 1] + (-1 if anchor[i - 1] == other[j - 1] else radix):
            gaps[2 * i - 1] = (other[j - 1],)
            i, j = i - 1, j - 1
        elif i and cost == dp[i - 1][j] + radix:
            i -= 1
        else:
            gaps[2 * i] = (other[j - 1],) + gaps[2 * i]
            j -= 1
    return gaps


def _network(anchor, mass, sources, minimum):
    """Replace words and insertion runs only when local expected edits fall."""
    cells = [(defaultdict(float), defaultdict(set)) for _ in range(2 * len(anchor) + 1)]
    for seq, p in mass.items():
        for span, (votes, groups) in zip(_align(anchor, seq), cells):
            votes[span] += p
            groups[span].update(sources[seq])
    answer = []
    for i, (votes, groups) in enumerate(cells):
        old = (anchor[i // 2],) if i % 2 else ()
        # A one-token slot has risk 1 - posterior, including the deletion.
        if all(len(k) <= 1 for k in votes):

            def risk(k):
                return 1.0 - votes[k]

        else:

            def risk(k):
                return fsum(p * _distance(k, x) for x, p in votes.items())

        best = old
        cost = risk(old)
        for candidate in votes:
            if len(groups[candidate]) < minimum:
                continue
            v = risk(candidate)
            if v < cost - 1e-12:
                best, cost = candidate, v
        answer.extend(best)
    return tuple(answer)


def reconcile(texts, weights=None, groups=None, mode="consensus"):
    """Return a single hypothesis. All risks count word edits, without a reference.

    'medoid' chooses the input minimizing expected Levenshtein distance.
    'consensus' tries alignments on different pivots and only accepts a new
    string if its full-sequence expected distance strictly beats that medoid.
    Ties prefer higher posterior mass, then earlier input order.
    """
    if mode not in ("medoid", "consensus"):
        raise ValueError("Expected mode medoid or consensus")
    if isinstance(texts, str):
        raise TypeError("Supply a sequence of hypotheses")
    texts = list(texts)
    if not texts:
        return ""
    mass, sources, display, minimum = _rows(texts, weights, groups)

    def risk(seq):
        return fsum(p * _distance(seq, other) for other, p in mass.items() if other != seq)

    lead = max(mass, key=mass.get)
    # Triangle inequality proves that a majority hypothesis is already optimal.
    if mass[lead] >= 0.5:
        return " ".join(display[lead][1])
    ranked = sorted(mass, key=lambda s: (round(risk(s), 12), -mass[s]))
    medoid = ranked[0]
    if mode == "medoid":
        return " ".join(display[medoid][1])
    best, cost = medoid, risk(medoid)
    for pivot in dict.fromkeys((medoid, lead, ranked[1])):
        proposal = _network(pivot, mass, sources, minimum)
        if proposal in mass:
            continue
        candidate = risk(proposal)
        if candidate < cost - 1e-12:
            best, cost = proposal, candidate
    if best in display:
        return " ".join(display[best][1])
    rendering = {}
    for seq in sorted(mass, key=mass.get, reverse=True):
        for word, shown in zip(seq, display[seq][1]):
            rendering.setdefault(word, shown)
    return " ".join(rendering[word] for word in best)


def fuse(usr, auto, stock, encoder, mirror, *, equal=True):
    """Merge three families. Supply lists of (string, score) pairs.

    Use log scores for USR2.0 and Auto-AVSR, and nonnegative masses
    for each of the three FLARE views. The views share one vote.
    """

    def unpack(rows):
        if not rows:
            raise ValueError("Each reader must supply candidates")
        words, scores = zip(*rows, strict=True)
        if not all(isinstance(t, str) for t in words):
            raise ValueError("Each candidate needs a string")
        return list(words), list(map(float, scores))

    a, sa = unpack(usr)
    b, sb = unpack(auto)
    c, sc = unpack([*stock, *encoder, *mirror])
    total = sum(sc)
    if any(v < 0 for v in sc) or total <= 0 or not isfinite(total):
        raise ValueError("Expected nonnegative finite FLARE weights with positive sum")
    pa, pb = posterior(sa, 1.25), posterior(sb, 1.3)
    pc = [s / total for s in sc]
    mix = (1.0, 1.0, 1.0) if equal else (0.45, 0.275, 0.275)
    weights = [w * s for w, dist in zip(mix, (pa, pb, pc)) for s in dist]
    return reconcile(a + b + c, weights)


def restore(anchor, auto, views, extra=()):
    """Check changes to a long draft against other drafts and visual readings.

    Supply the anchor draft, the Auto-AVSR reading, three alternative
    visual readings and either two supporting drafts or no extra drafts.
    """
    if len(extra) not in (0, 2):
        raise ValueError("Provide zero or two supporting drafts")
    if len(views) != 3:
        raise ValueError("Provide three supporting visual views")
    main = anchor.upper().split()

    def align(text):
        return _align(main, text.upper().split())

    seq = [(main[i // 2],) if i % 2 else () for i in range(len(main) * 2 + 1)]
    visual = [align(x) for x in (auto, *views)]
    versions = [align(x) for x in extra]
    out = []
    for i, word in enumerate(seq):
        a = visual[0][i]
        votes = Counter(z[i] for z in visual[1:])
        siblings = [z[i] for z in versions]
        choice = word
        if (
            siblings
            and siblings[0] == siblings[1]
            and (siblings[0] == a or votes[siblings[0]] >= 2)
        ):
            choice = siblings[0]
        if not word and a and len(a) <= 3 and votes[a] >= 2 and 1 < i < len(seq) - 2:
            # Require the exact phrase between the same two words. A word
            # aligned as a substitution elsewhere must not trigger recovery.
            count = sum(
                1 for z in visual if z[i - 1] == seq[i - 1] and z[i] == a and z[i + 1] == seq[i + 1]
            )
            if count >= 3:
                choice = a
        out.extend(choice)
    return " ".join(out)
