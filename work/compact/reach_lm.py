"""CUDA context evidence for visually proposed replacement, insertion or deletion."""

from collections import Counter


def proposals(s):
    return {w for w in [*s["d"], *s["w"], *s["b"], s["m"]] if w is not None and len(w.split()) <= 2}


def rows(data):
    for key, minute in data.items():
        a = minute["anchor"].split()
        assert len(minute["slots"]) == 2 * len(a) + 1
        for i, s in enumerate(minute["slots"]):
            w = a[i // 2] if i % 2 else ""
            alts = proposals(s) - {w}
            if w or alts:
                c = Counter(s["d"])
                for v in sorted(alts):
                    c.setdefault(v, 0)
                yield dict(
                    key=key,
                    i=i,
                    w=w,
                    counts=c,
                    left=a[: i // 2][-18:],
                    right=a[(i + 1) // 2 :][:18],
                    s=s,
                )
