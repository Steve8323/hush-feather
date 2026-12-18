"""Only visual reader outputs enter the compact language stage."""

from turn_read import visual
from turn_vision import LONG
from stitch_vote import stitch


def minute(r, a):
    if not {"short_face", "short_check", "short_usr", "long_face", "long_check"} <= a.keys():
        raise ValueError("Use turn_read.py --policy both")
    return dict(
        anchor=visual(r, a, "short"),
        usr=r["usr"]["vote"],
        flare=r["flare"]["vote"],
        mixed=visual(r, a, "both"),
        mouth=visual(r),
        long=stitch({**r, **a}, LONG),
        blend=r["blend"]["vote"],
        **{k: x["vote"] for k, x in a.items()}
    )
