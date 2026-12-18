"""Selected single-view rule, independent of reference transcripts or clip identity."""

from lean import select, rules

THRESHOLD = 0.90
OPTIONS = dict(raw=0.25)


def early(usr):
    text, p = rules.pair._usr(usr)[0]
    return (text if p >= THRESHOLD else None), p


def final(usr, forward, reverse):
    first, _ = early(usr)
    return first if first is not None else select(usr, forward, reverse, **OPTIONS)
