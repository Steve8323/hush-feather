"""Hush Nano on-disk codec. Conversion and decode require NVIDIA. Keep FP32 visual math."""

import math
import pack


def block_fit(x):
    """Choose grid phase and step per group of 32. Code step log2 in 7 bits.
    One shared FP16 offset/range per 4096 values. Evaluate after quantizing step.
    """
    import torch

    assert x.is_cuda and x.dtype == torch.float32
    z = x.reshape(-1, 32)
    peak = z.abs().amax(1, keepdim=True).clamp_min(1.0e-10)
    # Retain zero exactly on zero-centred groups. The other grid has half-step offsets.
    stride = 128
    p = (peak / 7.5).log2().reshape(-1)
    pp = torch.nn.functional.pad(p, (0, (-p.numel()) % stride), value=-60).reshape(-1, stride)
    hi = (pp.amax(1) + 0.30).half()
    lo = torch.maximum(pp.masked_fill(pp <= -34, 60).amin(1) - 0.70, hi.float() - 6)
    step = ((hi.float() - torch.minimum(lo, hi.float() - 1.5)) / 127).half()
    top = hi.float().repeat_interleave(stride)[: p.numel(), None]
    st = step.float().repeat_interleave(stride)[: p.numel(), None]

    def index(scale):
        return ((top - scale.clamp_min(1.0e-12).log2()) / st).round().clamp(0, 127)

    def deq(c):
        return (top - st * c).exp2()

    best = torch.full_like(peak, float("inf"))
    code = torch.zeros_like(peak, dtype=torch.uint8)
    for phase in [0.0, 0.5]:
        zero = 8 - phase
        for fac in (1.0, 0.94, 0.87, 0.79, 1.07):
            s = peak * (fac / (7 + phase))
            q = (z / s + zero).round().clamp(0, 15) - zero
            s = (q * z).sum(1, keepdim=True) / q.square().sum(1, keepdim=True).clamp_min(1)
            c = index(s)
            s = deq(c)
            q = (z / s + zero).round().clamp(0, 15) - zero
            err = (z - q * s).square().sum(1, keepdim=True)
            use = err < best
            code = torch.where(use, c.to(torch.uint8) + (128 if phase else 0), code)
            best = torch.minimum(best, err)
    zero = 8 - 0.5 * (code >> 7).float()
    q = (z / deq((code & 127).float()) + zero).round().clamp(0, 15).to(torch.uint8)
    return q[:, ::2] | (q[:, 1::2] << 4), code, torch.stack((hi, step))


def fit5(x, floor):
    """Fit 32 symbols per 64 weights. Keep broadly distributed steps entropy-codable."""
    import torch

    z = x.reshape(-1, 64)
    peak = z.abs().amax(1, keepdim=True).clamp_min(1.0e-10)
    lower = (z.square().mean(1, keepdim=True).sqrt() * floor).clamp_min(1.0e-10)
    logs = (peak / 15.5).log2().flatten()
    # Relative log steps handle the tails of attention and embedding tables.
    tile = 128
    p = torch.nn.functional.pad(logs, (0, (-len(logs)) % tile), value=-60).view(-1, tile)
    high = (p.amax(1) + 1.7).half()
    low = p.masked_fill(p <= -34, 60).amin(1) - 0.4
    step = ((high.float() - low).clamp(2.4, 9.0) / 127).half()
    hi = high.float().repeat_interleave(tile)[: len(z), None]
    st = step.float().repeat_interleave(tile)[: len(z), None]

    def scale(c):
        return (hi - c * st).exp2()

    best = torch.full_like(peak, float("inf"))
    code = torch.zeros_like(peak, dtype=torch.uint8)
    for phase in (0.0, 0.5):
        zero = 16 - phase
        base = torch.maximum(peak / (15 + phase), lower)
        for ratio in (0.96, 1.0, 1.024, 1.052, 1.086, 1.13):
            s = base * ratio
            q = (z / s + zero).round().clamp(0, 31) - zero
            opt = (z * q).sum(1, keepdim=True) / q.square().sum(1, keepdim=True).clamp_min(1)
            c = ((hi - torch.maximum(lower, opt).log2()) / st).round().clamp(0, 127)
            s = scale(c)
            q = (z / s + zero).round().clamp(0, 31) - zero
            err = (z - q * s).square().sum(1, keepdim=True)
            code = torch.where(err < best, c.to(torch.uint8) + (128 if phase else 0), code)
            best = torch.minimum(best, err)
    zero = 16 - 0.5 * (code >> 7).float()
    q = (z / scale((code & 127).float()) + zero).round().clamp(0, 31).to(torch.uint8)
    return q, code, torch.stack((high, step))


def encode(state, floor=None):
    import torch

    assert torch.cuda.is_available()
    out = {}
    for k, x in state.items():
        if not x.is_floating_point() or x.ndim < 2:
            out[k] = ("raw", x.detach().cpu().contiguous().clone())
        elif x.ndim == 2 and x.shape[1] % 128 == 0:
            z = x.cuda().float()
            if floor is not None:
                q, c, h = fit5(z, floor)
                out[k] = ("q5", tuple(z.shape), q.cpu(), c.cpu(), h.cpu())
                continue
            q, c, h = block_fit(z)
            out[k] = ("q4", tuple(z.shape), q.cpu(), c.cpu(), h.cpu())
        elif x.ndim >= 3 and x.numel() >= 2048:
            z = x.cuda().float().flatten(1)
            scale = (z.abs().amax(1, keepdim=True) / 127).clamp_min(1e-10)
            q = (z / scale).round().clamp(-127, 127).to(torch.int8)
            out[k] = ("q8", tuple(x.shape), q.cpu(), scale.cpu())
        else:
            out[k] = ("half", x.half().contiguous().cpu().clone())
    return out


def expand(record):
    import torch

    mode = record[0]
    if mode == "raw":
        return record[1].cuda()
    if mode == "half":
        return record[1].cuda().float()
    if mode == "q8":
        return (record[2].cuda().float() * record[3].cuda()).reshape(record[1])
    if mode not in ("q4", "q5"):
        raise ValueError("Unexpected tensor record")
    _, shape, packed, codes, table = record
    hi, step = table.cuda().float().unbind()
    codes = codes.cuda()
    c = (codes & 127).reshape(-1).float()
    top = hi.repeat_interleave(128)[: len(c)]
    st = step.repeat_interleave(128)[: len(c)]
    step = (top - st * c).exp2().reshape(-1, 1)
    if mode == "q5":
        zero = 16 - 0.5 * (codes >> 7).float()
        return ((packed.cuda().float() - zero) * step).reshape(shape)
    zero = 8 - 0.5 * (codes >> 7).float()
    v = packed.cuda()
    q = torch.stack([v & 15, v >> 4], dim=-1).reshape(-1, 32).float()
    return ((q - zero) * step).reshape(shape)


def save_state(path, state, extra, floor=None):
    import zstandard as zs, torch

    packed = encode(state, floor)
    with path.open("xb") as f, zs.ZstdCompressor(level=2).stream_writer(f, closefd=False) as stream:
        torch.save({"packed": packed, "extra": extra}, stream)
    loaded = load_state(path)
    assert loaded["extra"] == extra and loaded["packed"].keys() == packed.keys()
    sums = torch.zeros(3, dtype=torch.float64, device="cuda")
    for k, v in loaded["packed"].items():
        x = state[k].cuda()
        y = expand(v)
        assert y.shape == x.shape and torch.equal(y, expand(packed[k]))
        if x.is_floating_point():
            sums[0] += x.float().square().sum()
            sums[1] += (x.float() - y).square().sum()
            sums[2] += torch.count_nonzero(~torch.isfinite(y))
        else:
            assert torch.equal(x, y)
    norm, err, bad = sums.tolist()
    assert not bad and 0 <= err < 0.02 * norm
    result = dict(
        tensors=len(state),
        relative_l2=math.sqrt(err / norm),
        bytes=path.stat().st_size,
        sha256=pack.digest(path),
    )
    print(path.name, result, flush=True)
    return result


def load_state(path):
    import zstandard as zs, torch, io

    with path.open("rb") as f, zs.ZstdDecompressor().stream_reader(f) as r:
        b = io.BytesIO()
        while chunk := r.read(8 << 20):
            b.write(chunk)
            if b.tell() > 2_400_000_000:
                raise ValueError("Oversized file")
        b.seek(0)
    return torch.load(b, map_location="cpu", weights_only=True)


def restore(path, meta):
    if path.stat().st_size != meta["bytes"] or pack.digest(path) != meta["sha256"]:
        raise ValueError("Wrong weights")
    obj = load_state(path)
    if len(obj["packed"]) != meta["tensors"]:
        raise ValueError("Bad tensor count")
    return {k: expand(v) for k, v in obj["packed"].items()}, obj["extra"]
