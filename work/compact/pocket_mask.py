"""Bidirectional masked rescoring of competing mouth readings. No audio or external editor."""

from rapidfuzz.distance import Levenshtein as lev

# Same mapping as hush-one-base/ss/visemes.py, no g2p fallback for unknowns.
GROUPS = [
    "P B M",
    "F V",
    "TH DH",
    "T D N S Z",
    "L",
    "SH ZH CH JH",
    "K G NG HH",
    "R",
    "W",
    "Y EH EY IH IY",
    "AA AE AH AO AW AY",
    "OW OY UH UW",
    "ER",
]
SHAPE = {p: i for i, g in enumerate(GROUPS) for p in g.split()}


def dictionary(path):
    data = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.partition("#")[0].split()
            if not parts:
                continue
            word, *phones = parts
            if "(" in word:
                continue
            seq = []
            for p in phones:
                v = SHAPE.get(p.rstrip("012"))
                if v is not None and (not seq or seq[-1] != v):
                    seq.append(v)
            if seq:
                data[word.upper()] = tuple(seq)
    return data


def compatible(w, t, lex):
    if not w or not t:
        return False
    a, b = lex.get(w), lex.get(t)
    return bool(a and b and (a == b or min(len(a), len(b)) >= 4 and lev.distance(a, b) == 1))
