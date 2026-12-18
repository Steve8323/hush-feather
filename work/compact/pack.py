"""Load the visual networks and prepare USR from the upstream checkpoint on NVIDIA."""

from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import is_zipfile

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "hush-video-exact-v1"
USR = "42aef587d507aa390873b2744ffb3a306b37267fa88c803e6cb950112794d318"
CODE = "dd89f90b57dde7f951e1b4452a897095bb8ad17a4cd68e6c59a653043e8852c6"
FLARE = "ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25"
UPDATES = {
    11: "9982fabf78eea209bf5bde8ccaf50c74c5614dd0135572b409989943dc256283",
    23: "aa554fa51c448eeabd34fbcb3fa90b4c99453feba7a8c2976694ea79e99a6ebe",
    47: "c38b3741d4a75e69752f20137f7140e98bec55fa7967199385fdd97472bb624f",
}
EXPECTED = {"usr": (1037, 3737214568), "flare": (704, 1543272192), "update": (1, 9437184)}
PINS = {"usr": USR, "code": CODE, "flare": FLARE, **{f"delta_{s}": v for s, v in UPDATES.items()}}
# No use on the xs_v-only path, visual CTC, visual decoder or reverse scoring.
REMOVED = (
    "encoder.frontend_a",
    "encoder.linear_a",
    "encoder.linear_av",
    "ctc_a",
    "ctc_av",
    "decoder.out_layer_a",
    "decoder.out_layer_av",
)
# The shared normalization and entire post_extract_proj remain unchanged.
# In particular, no columns of a joint projection are removed.
FLARE_LIVE = (
    "feature_extractor_video_lip.",
    "layer_norm.",
    "post_extract_proj.",
    "encoder.layers.",
    "decoder.embed_tokens.",
    "decoder.layers.",
    "decoder.layer_norm.",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_gpu():
    if sys.platform == "darwin":
        raise RuntimeError("NVIDIA CUDA required")
    import torch

    if (
        not torch.version.cuda
        or not torch.cuda.is_available()
        or getattr(torch.version, "hip", None)
    ):
        raise RuntimeError("NVIDIA CUDA required")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch


def backends():
    spec = importlib.util.spec_from_file_location("compact_predict", ROOT / "stream/predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fw, rev, search, pair, fusion = module.load_backends()
    check(
        (rev.CODE, rev.CHECKPOINT, fw.flare.WEIGHTS, fw.DELTAS) == (CODE, USR, FLARE, UPDATES),
        "Reader pins do not match packer",
    )
    return module, fw, rev, search, pair, fusion


def count(state):
    return dict(
        tensors=len(state),
        elements=sum(x.numel() for x in state.values()),
        bytes=sum(x.numel() * x.element_size() for x in state.values()),
    )


def same(torch, before, after):
    # Compare representations. This distinguishes signed zeros and NaN payloads.
    a = before.detach().reshape(-1).contiguous().view(torch.uint8)
    b = after.detach().reshape(-1).contiguous().view(torch.uint8)
    return before.shape == after.shape and before.dtype == after.dtype and torch.equal(a, b)


def read_pt(torch, path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))


def save_verified(torch, path, state, **extra):
    # A view may retain a large backing allocation. Write only its logical values.
    sizes = count(state)
    check(
        (sizes["tensors"], sizes["bytes"]) == EXPECTED[path.stem],
        "Wrong live tensor count or precision",
    )
    standalone = {}
    for k, t in state.items():
        v = t.detach()
        check(v.device.type == "cpu" and v.layout == torch.strided, "Expected dense CPU tensors")
        if (
            not v.is_contiguous()
            or v.storage_offset()
            or v.untyped_storage().nbytes() != v.numel() * v.element_size()
        ):
            v = v.clone(memory_format=torch.contiguous_format)
        standalone[k] = v
    torch.save({"state": standalone, **extra}, path)
    saved = read_pt(torch, path)
    restored = saved.pop("state")
    check(saved == extra and set(restored) == set(state), "Tensor keys or metadata changed")
    for k, t in state.items():
        check(same(torch, t, restored[k]), "Tensor mismatch: " + k)
    return dict(
        sha256=digest(path),
        file_bytes=path.stat().st_size,
        retained=sizes,
        verified_tensors=len(state),
    )


def usr_skeleton(code, root):
    # The distribution includes the pinned upstream Python files in source form.
    sys.path.insert(0, str(Path(code).resolve()))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from utils.utils import UNIGRAM1000_LIST as vocab

    check(
        len(vocab) == 1049 and vocab[:2] == ["<blank>", "<unk>"] and vocab[-1] == "<eos>",
        "Wrong USR tokenizer",
    )
    cfg = SimpleNamespace(
        idim=512,
        adim=1280,
        aheads=16,
        eunits=5120,
        elayers=32,
        ddim=1280,
        dheads=16,
        dunits=5120,
        dlayers=9,
        gamma_init=0.1,
    )
    return E2E(len(vocab), cfg), vocab


def remove_audio(model):
    for name in REMOVED:
        parent, _, attr = name.rpartition(".")
        module = model.get_submodule(parent) if parent else model
        check(getattr(module, attr) is not None, "Missing expected USR module " + name)
        setattr(module, attr, None)


def split_usr(full):
    omit = tuple(name + "." for name in REMOVED)
    return {k: v for k, v in full.items() if not k.startswith(omit)}


def build_usr(torch, args, dest, tmp):
    src = args.usr_checkpoint
    check(digest(src) == USR, "Wrong USR checkpoint")
    raw = read_pt(torch, src)
    state = raw.get("state_dict", raw)
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    prefix = "model.backbone."
    if any(k.startswith(prefix) for k in state):
        state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    model, _ = usr_skeleton(args.code, tmp)
    # Strictly validate the whole backbone before pruning known modules.
    model.load_state_dict(state, strict=True)
    remove_audio(model)
    keep = split_usr(state)
    check(set(keep) == set(model.state_dict()), "USR visual schema mismatch")
    report = save_verified(torch, dest / "usr.pt", keep)
    report.update(
        base_file_bytes=src.stat().st_size,
        backbone=count(state),
        removed_audio=count({k: v for k, v in state.items() if k not in keep}),
    )
    return report
