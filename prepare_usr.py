"""Build the five-bit visual weights from a local USR 2.0 Huge checkpoint."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work/compact"))
import pack
import nano_codec


def build(src):
    folder = ROOT / "model"
    target = folder / "usr.zst"
    cfg = json.loads((ROOT / "feather.json").read_text())
    assert pack.digest(folder / "manifest.json") == cfg["manifest"]
    meta = json.loads((folder / "manifest.json").read_text())
    expected = meta["usr"]
    if target.exists() or target.is_symlink():
        if not target.is_symlink() and pack.digest(target) == expected["sha256"]:
            print("Verified existing USR visual weights.")
            return
        raise FileExistsError(f"Refusing to replace {target}")
    if not src.is_file():
        raise FileNotFoundError(src)
    torch = pack.require_gpu()
    with TemporaryDirectory(dir=folder) as scratch, torch.no_grad():
        tmp = Path(scratch)
        args = SimpleNamespace(usr_checkpoint=src, code=ROOT / "vendor/usr2")
        pack.build_usr(torch, args, tmp, tmp)
        keep = pack.read_pt(torch, tmp / "usr.pt")
        state = keep.pop("state")
        dest = tmp / "usr.zst"
        info = nano_codec.save_state(dest, state, keep, meta["floor"])
        if any(info[k] != expected[k] for k in ("sha256", "bytes", "tensors")):
            raise ValueError(
                "Different USR build. Check CUDA, PyTorch and zstandard versions in BASE.md."
            )
        os.link(dest, target)
    print("Verified USR visual weights", info["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Upstream fine-tuned Huge, high-resource .pth"
    )
    if not __debug__:
        parser.error("Do not disable assertions")
    build(parser.parse_args().checkpoint)
