"""A visual-only sensitivity test with one additional reflected camera view.

The default reflected coefficient is 0.20. Each remaining stream keeps
its original share of the remaining mass. Use the best timed path in
each reflected window, never counting its other beams as extra votes.
"""

from stitch_vote import stitch

PRIMARY = 0.20
LEVELS = (0.10, PRIMARY, 0.30)
SHORT = dict(blend=0.25, usr=0.10, flare=0.30, short_check=0.20, short_usr=0.15)


def mix(raw, extra, mirror, weight=PRIMARY):
    """Return the visual draft, given mouth, face, and reflected readings.

    mirror is the dict emitted by reach_beam.run, containing timed windows.
    weight=0 is an explicit exact control. Exclude the extra columns in that
    case so they cannot change the dynamic alignment even with zero weight.
    """
    if not 0 <= weight < 1:
        raise ValueError("Expected a reflected mass from 0 inclusive to 1 exclusive")
    streams = {**raw, **extra}
    if weight == 0:
        return stitch(streams, SHORT)
    masses = {k: (1 - weight) * v for k, v in SHORT.items()}
    masses["mirror"] = weight
    streams["mirror"] = mirror
    return stitch(streams, masses)
