"""From the Hush visual research reader, wsp/avola/support.py. See turn_helpers.py."""


def vote(windows):
    """Position vote over overlapping windows (Appendix G analogue).

    Align each reading to draft words in its span. There are no insertion
    slots. A vote for deletion can win, but ties retain the draft word.
    """
    from collections import Counter
    from rapidfuzz.distance import Levenshtein

    words = [
        w
        for row in windows
        for w in row["words"]
        if row["commit_start"] <= w["mid"] < row["commit_end"]
    ]
    votes = [Counter() for _ in words]
    for row in windows:
        ids = [i for i, w in enumerate(words) if row["start"] <= w["mid"] < row["end"]]
        a = [words[i]["word"] for i in ids]
        b = [w["word"] for w in row["words"]]
        for action, begin, end, other, stop in Levenshtein.opcodes(a, b):
            if action == "insert":
                continue
            for k in range(begin, end):
                votes[ids[k]]["" if action == "delete" else b[other + k - begin]] += 1
    chosen = []
    for raw, counter in zip(words, votes, strict=True):
        order = counter.most_common(2)
        best = raw["word"] if len(order) > 1 and order[0][1] == order[1][1] else order[0][0]
        if best:
            chosen.append(best)
    return " ".join(chosen)
