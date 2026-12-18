"""One adapted FLARE pass after USR. Only shortlists are cross-scored."""

import rules

VIEW = "encoder"


def select(
    usr, forward, reverse, k=10, n=20, temp=1.0, weight=0.5, strength=0.8, raw=0.0, ratio=0.5
):
    u = usr[:k]
    group = {VIEW: dict(beam=forward["beam"][:n], usr=forward["usr"][: len(u)])}
    rev = {VIEW: reverse[:n]}
    return rules.merge(rules.mass(u, group, rev, (VIEW,), temp, weight, ratio, raw, strength))
