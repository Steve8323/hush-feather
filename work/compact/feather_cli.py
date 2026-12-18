"""Read one minute of synchronized lip and face crops on NVIDIA CUDA."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
import feather_read as fr
from feather_policy import choose, SETTINGS

HOME = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--head", choices=("original", "distilled"))
    p.add_argument("--editor", choices=("standard", "expanded", *SETTINGS))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report and args.report.exists():
        p.error("Use a new report path")
    cfg = json.loads((HOME / "feather.json").read_bytes())
    mode = args.head or cfg["head"]
    editor = args.editor or cfg["editor"]
    if mode not in ("original", "distilled") or editor not in ("standard", "expanded", *SETTINGS):
        p.error("Unexpected configuration")
    head = HOME / "head.pt"
    if mode == "original":
        head = None
    elif hashlib.sha256(head.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("Wrong output layer")
    with np.load(args.input, allow_pickle=False) as data:
        samples = [("minute", data["lip"], data["face"], {})]
    [(key, row)] = fr.recognize(
        HOME / "model", HOME / "vendor/usr2", cfg["manifest"], samples, head
    )
    standard = row["text"]
    if editor != "standard":
        row["text"] = choose(*row["trace"], editor)
    report = dict(
        head=mode,
        editor=editor,
        text=row["text"],
        visual=row["visual"],
        standard=standard,
        expanded=row["extended"],
        stats=row["stats"],
    )
    if args.report:
        with args.report.open("x") as f:
            json.dump(report, f, allow_nan=False)
    print(report["text"])


if __name__ == "__main__":
    main()
