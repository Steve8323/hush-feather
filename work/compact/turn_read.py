"""Run one minute from 25 Hz grayscale mouth pixels, optionally adding the matching face.
Write intermediate timed readings to feed a separately loaded editor. No automatic cloud jobs.
"""

from pathlib import Path
import numpy as np
from stitch_vote import stitch
from turn_vision import SHORT, MIX

HERE = Path(__file__).resolve().parent
TOP = HERE.parents[1]
SIDE_SHA = "b85005c7942a7acf0473c0951c1bd50802ad897a2392389530f7af038f830824"


def visual(rows, extra=None, policy="short"):
    if policy == "mouth" or not extra:
        return stitch(rows)
    if policy not in ("short", "both"):
        raise ValueError("Unknown view")
    return stitch({**rows, **extra}, SHORT if policy == "short" else MIX)


def clips(lip, face, spans):
    for name, x in [("lip", lip), ("face", face)]:
        if name == "face" and x is None:
            continue
        if x is None or x.dtype != np.uint8 or x.shape != (1500, 96, 96):
            raise ValueError("Expected " + name + " uint8 [1500,96,96] at 25 frames/s")
    return [
        dict(id=i, span=s, lip=lip[s[0] : s[-1]], face=None if face is None else face[s[0] : s[-1]])
        for i, s in enumerate(spans)
    ]
