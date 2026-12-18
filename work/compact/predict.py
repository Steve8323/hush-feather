"""Run the single-view, early-exit two-reader Hush decoder on a single utterance."""

from lean import select
from package_rule import early

POLICY = "r0.25w0.5s0.3"


def decision(usr, forward, reverse):
    ready, _ = early(usr)
    if ready is not None:
        return ready
    return select(usr, forward, reverse, raw=0.25, strength=0.3)
