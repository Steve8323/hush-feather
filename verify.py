"""Verify local source and word counts. Optional switches also verify model files."""

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def inventory(text):
    pins = {}
    for row in text.splitlines():
        pair = row.split("  ", 1)
        if len(pair) != 2 or not re.fullmatch("[0-9a-f]{64}", pair[0]):
            raise ValueError("Invalid checksum record")
        pin, name = pair
        if (
            name in pins
            or not name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or str(Path(name)) != name
        ):
            raise ValueError("Untrusted path in inventory")
        pins[name] = pin
    if not pins:
        raise ValueError("Empty checksum file")
    return pins


def verify(root, pins):
    for name, expected in pins.items():
        p = root / name
        if not p.is_file() or p.resolve() != p:
            raise ValueError(f"Missing or linked file: {name}")
        with p.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong checksum: {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--research", action="store_true", help="Verify research supplement before USR conversion"
    )
    group.add_argument(
        "--model",
        action="store_true",
        help="Verify all model files including the prepared USR branch",
    )
    args = p.parse_args()
    files = inventory((ROOT / "SHA256SUMS").read_text())
    verify(ROOT, files)
    print("Verified", len(files), "source and data files")
    if args.model or args.research:
        files = inventory((ROOT / "MODEL.sha256").read_text())
        if args.research:
            del files["model/usr.zst"]
        verify(ROOT, files)
        print("Verified", len(files), "model files")
    subprocess.run(
        [sys.executable, "-ESB", str(ROOT / "intervals.py"), "--check"], cwd=ROOT, check=True
    )


if __name__ == "__main__":
    main()
