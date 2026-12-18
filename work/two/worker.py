"""FLARE decoding and hypothesis conversion."""

import math

import numpy as np
import torch

from wsp.avola import learn_beam, learn_encoder as enc
from wsp.lips import flare

USR = "032da81f795527fb336ff76f04c95fe86e0b7732f3abbfffa6849925258c4256"
DELTAS = {
    11: "9982fabf78eea209bf5bde8ccaf50c74c5614dd0135572b409989943dc256283",
    23: "aa554fa51c448eeabd34fbcb3fa90b4c99453feba7a8c2976694ea79e99a6ebe",
    47: "c38b3741d4a75e69752f20137f7140e98bec55fa7967199385fdd97472bb624f",
}


def render(vocab, seq):
    # Original rescue_search.render, after beam search deduplicates its own strings.
    return " ".join(
        "".join(vocab[i] for i in seq)
        .replace("▁", " ")
        .replace("<", " ")
        .replace(">", " ")
        .upper()
        .split()
    )


def packed(vocab, item):
    n = item["n"]
    if n != len(item["ids"]) + 1 or not math.isfinite(item["score"]):
        raise ValueError("Malformed FLARE beam")
    return dict(
        text=render(vocab, item["ids"]),
        score=item["score"],
        n=n,
        tokens=n - 1,
        logp=item["score"] * n,
        capped=item["capped"],
    )
