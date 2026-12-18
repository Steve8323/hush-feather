"""Import both reader backends in separate namespaces."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAX_USR = 10


def module(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def load_backends():
    # The two worker.py files have distinct namespaces. Their original CLIs stay dormant.
    sys.path[:0] = [
        str(x)
        for x in (
            HERE,
            ROOT / "two",
            ROOT / "reverse",
            ROOT / "decode",
            ROOT / "joint",
            ROOT / "hush-one-base",
            ROOT,
        )
    ]
    import usr_search
    import pair
    import fusion

    forward = module("flare_backend", ROOT / "two" / "worker.py")
    reverse = module("usr_backend", ROOT / "reverse" / "worker.py")
    return forward, reverse, usr_search, pair, fusion
