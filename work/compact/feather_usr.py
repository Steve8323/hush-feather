"""Inference-only USR loader for the five-bit visual checkpoint.

Keep FP32 linear algebra and the original ESPnet module call paths. Page
Q5 matrices at each attribute access, leaving the packed bytes either in
host RAM or on CUDA. A full decoder avoids paging at every search step.

Use the CUDA device active at load time. Run under torch.no_grad, without
autocast. Do not train, move, serialize, or use parametrization caching on
this model. Attention visualization is intentionally disabled.
"""

from pathlib import Path

if __package__:
    from . import pack, nano_codec
else:
    import pack, nano_codec


def _placement(name, mode, encoder, decoder):
    if mode != "q5":
        return "full"
    if name.startswith("encoder."):
        return encoder
    if name.startswith("decoder."):
        return decoder
    return "full"


def _clear_attn(module, _args, _output):
    # ESPnet keeps the softmax on self.attn after each invocation. It has
    # already been consumed by the attention-value product before this hook.
    if getattr(module, "attn", None) is not None:
        module.attn = None


def _clear_hooks(model):
    count = 0
    for module in model.modules():
        if callable(getattr(module, "forward_attention", None)):
            module.register_forward_hook(_clear_attn)
            count += 1
    return count


def _page(torch, rec, placement, device, pin):
    """Contiguous rows of 64 uint8 symbols and one zero/scale pair per row.

    Compute scales once using the same CUDA operations and dtypes as
    nano_codec.expand. One host-to-device copy then supplies the entire
    matrix, including its metadata. No CPU dequantization or FP16 cast.
    """
    _, shape, q, codes, table = rec
    if q.dtype != torch.uint8 or tuple(q.shape) != (codes.numel(), 64):
        raise ValueError("Expected 64-column Nano 5 symbol groups")
    if codes.dtype != torch.uint8 or tuple(codes.shape) != (len(q), 1):
        raise ValueError("Incorrect Nano 5 phase table")
    codes = codes.to(device)
    hi, step = table.to(device).float().unbind()
    idx = (codes & 127).reshape(-1).float()
    top = hi.repeat_interleave(128)[: len(idx)]
    st = step.repeat_interleave(128)[: len(idx)]
    scales = (top - st * idx).exp2().reshape(-1, 1)
    zero = 16 - 0.5 * (codes >> 7).float()
    params = torch.cat((zero, scales), dim=1)
    size = q.numel()
    slab = torch.empty(
        size + 8 * len(q),
        dtype=torch.uint8,
        device="cpu" if placement == "host" else device,
        pin_memory=bool(placement == "host" and pin),
    )
    slab[:size].copy_(q.reshape(-1))
    slab[size:].view(torch.float32).view(-1, 2).copy_(params)
    return slab


def _unpack(torch, slab, shape, device):
    live = slab.to(device=device, non_blocking=True)
    size = live.numel() // 72 * 64
    params = live[size:].view(torch.float32).view(-1, 2)
    matrix = live[:size].view(-1, 64).float()
    matrix.sub_(params[:, :1])
    matrix.mul_(params[:, 1:])
    return matrix.view(shape)


def _install(torch, model, records, decoder, encoder, pin, verify):
    device = torch.device("cuda", torch.cuda.current_device())

    class Page(torch.nn.Module):
        def __init__(self, slab, shape):
            super().__init__()
            # Ordinary attributes deliberately stay off the .cuda() walk.
            self.slab = slab
            self.shape = shape

        def forward(self, unused):
            return _unpack(torch, self.slab, self.shape, device)

    state = model.state_dict()
    pack.check(set(records) == set(state), "Incorrect USR checkpoint keys")
    model.eval().requires_grad_(False)
    stats = dict(
        decoder=decoder,
        encoder=encoder,
        host_bytes=0,
        packed_cuda_bytes=0,
        full_cuda_bytes=0,
        paged_matrices=0,
        verified_matrices=0,
        max_page_bytes=0,
    )
    pending = {}
    for name, rec in records.items():
        target = state[name]
        where = _placement(name, rec[0], encoder, decoder)
        if where == "full":
            tensor = nano_codec.expand(rec)
            pack.check(tensor.shape == target.shape, "USR tensor shape mismatch: " + name)
            state[name] = tensor
            stats["full_cuda_bytes"] += tensor.numel() * tensor.element_size()
            continue
        shape = rec[1]
        pack.check(
            tuple(target.shape) == shape and target.dtype == torch.float32,
            "USR paged matrix shape or dtype mismatch: " + name,
        )
        slab = _page(torch, rec, where, device, pin)
        if verify:
            pack.check(
                torch.equal(_unpack(torch, slab, shape, device), nano_codec.expand(rec)),
                "FP32 reconstruction mismatch: " + name,
            )
            stats["verified_matrices"] += 1
        stats["host_bytes" if where == "host" else "packed_cuda_bytes"] += slab.numel()
        stats["paged_matrices"] += 1
        stats["max_page_bytes"] = max(stats["max_page_bytes"], slab.numel())
        pending[name] = Page(slab, shape)
    # Keep CPU placeholders for paged weights until strict schema checks
    # finish. Never move the full skeleton onto the GPU.
    model.load_state_dict(state, strict=True, assign=True)
    del state
    for name, page in pending.items():
        parent, _, attr = name.rpartition(".")
        mod = model.get_submodule(parent)
        dummy = torch.empty(0, dtype=torch.float32, device=device)
        if attr in mod._parameters:
            dummy = torch.nn.Parameter(dummy, requires_grad=False)
        else:
            pack.check(attr in mod._buffers, "Not a USR tensor: " + name)
        setattr(mod, attr, dummy)
        torch.nn.utils.parametrize.register_parametrization(mod, attr, page, unsafe=True)
    model.eval().cuda()
    stats["attention_hooks"] = _clear_hooks(model)
    stats["resident_weight_bytes"] = stats["packed_cuda_bytes"] + stats["full_cuda_bytes"]
    return stats


def load(folder, code, tmp, info, decoder="packed", *, encoder="host", pin=True, verify=True):
    """Return model, vocabulary, and counts for paged and persistent storage.

    info is the already authenticated Nano 5 manifest. 'host' streams
    compressed matrices, 'packed' holds them on CUDA, and 'full' holds their
    FP32 reconstructions. Non-Q5 tensors and the small CTC head stay resident.
    verify checks each paged tensor once against Nano 5 on the same CUDA GPU.
    """
    if info.get("format") != "nano5-phase-64":
        raise ValueError("Expected Nano 5 weights")
    if not {encoder, decoder} <= {"host", "packed", "full"}:
        raise ValueError("Use host, packed or full for encoder and decoder")
    torch = pack.require_gpu()
    meta = info["usr"]
    path = Path(folder) / "usr.zst"
    pack.check(
        path.stat().st_size == meta["bytes"] and pack.digest(path) == meta["sha256"],
        "Incorrect USR file",
    )
    with torch.no_grad():
        model, vocab = pack.usr_skeleton(code, tmp)
        pack.remove_audio(model)
        records = nano_codec.load_state(path)["packed"]
        pack.check(len(records) == meta["tensors"], "Incorrect USR tensor count")
        stats = _install(torch, model, records, decoder, encoder, pin, verify)
    return model, vocab, stats
