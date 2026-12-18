"""Mount the student projection after the tied embedding, preserving the input vocabulary."""

import json, hashlib


def install(reader, path):
    import torch

    pin = json.loads((path.parent / "head.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError("Distillation head hash")
    w = torch.load(path, map_location="cpu", weights_only=True)["weight"]
    if w.shape != (1000, 768) or w.dtype != torch.float32:
        raise ValueError("Distillation head size")
    reader.tuned["distilled.weight"] = w.cuda()
