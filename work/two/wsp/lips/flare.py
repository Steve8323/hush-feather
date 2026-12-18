"""Inference primitives of the visual-only FLARE port. CUDA PyTorch 2.6+.
Reference source https://github.com/jxzhanggg/FLARE/tree/7c8f76c788a01f9270a3badfd2eeab45a979c44a
See repository root licenses/FLARE-MIT.txt. Separate FLARE weights by Zhang et al., CC BY-NC 4.0.
"""

import hashlib

import json

from pathlib import Path

import torch

import torch.nn.functional as F

SOURCE = "7c8f76c788a01f9270a3badfd2eeab45a979c44a"

REVISION = "6187ad650dc1786a8efc8b6bfbee37bbf62c4b2e"

URL = (
    f"https://huggingface.co/Anony94/FLARE-checkpoints/resolve/{REVISION}/"
    "exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt"
)

WEIGHTS = "ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25"

SCHEMA = "95a651923349618d3130035e46c0b68710e543c5a83cdaeddfc02b70bc223f03"


def _hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


class _Metadata:
    """Inert stand-in. No Fairseq or SentencePiece code is executed."""

    def __setstate__(self, state):
        if type(state) is dict and "symbols" in state:
            self.symbols = state["symbols"]


def load(path):
    """Load only the pinned release. Requires an NVIDIA GPU."""
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("CUDA required")
    if Path(path).stat().st_size != 4847720701 or _hash(path) != WEIGHTS:
        raise ValueError(f"Expected SHA256 {WEIGHTS} from {URL}")
    tags = (
        "fairseq.data.dictionary.Dictionary",
        "fairseq.data.encoders.sentencepiece_bpe.SentencepieceBPE",
        "sentencepiece.SentencePieceProcessor",
    )
    # mmap avoids copying optimizer weights into host RAM.
    with torch.serialization.safe_globals([(_Metadata, tag) for tag in tags]):
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = raw["model"]
    schema = json.dumps(
        {k: list(v.shape) for k, v in state.items()}, sort_keys=True, separators=(",", ":")
    ).encode()
    if hashlib.sha256(schema).hexdigest() != SCHEMA:
        raise ValueError("Unexpected tensor names or dimensions")
    vocab = raw["task_state"]["target_dictionary"].symbols
    if len(vocab) != 1000 or vocab[:4] != ["<s>", "<pad>", "</s>", "<unk>"]:
        raise ValueError("Unexpected vocabulary")
    omit = (
        "mask_emb",
        "whisper_stat",
        "feature_extractor_audio.",
        "linear.",
        "Quantizer.",
        "decoder.embed_positions._float_tensor",
    )
    weights = {
        name: value.to("cuda", torch.float32)
        for key, value in state.items()
        if not (name := key.removeprefix("encoder.w2v_model.")).startswith(omit)
    }
    return weights, vocab


def _linear(w, x, name):
    return F.linear(x, w[name + ".weight"], w.get(name + ".bias"))


def _ln(w, x, name, eps=1e-5):
    return F.layer_norm(x, (x.shape[-1],), w[name + ".weight"], w[name + ".bias"], eps)


def _rms(w, x, name):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w[name + ".weight"]


def _heads(x, heads):
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


def _attention(q, k, v):
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(-2)


def _mlp(w, x, p):
    y = F.silu(_linear(w, x, p + ".gate_proj")) * _linear(w, x, p + ".up_proj")
    return _linear(w, y, p + ".down_proj")


def _kv(w, x, p):
    return tuple(_heads(_linear(w, x, p + part + "_proj"), 4) for part in ("k", "v"))


def _step(w, x, cross, prior, parents):
    """One query per prefix. Only preceding or current tokens are in the KV cache."""
    cache = []
    for i, encoded in enumerate(cross):
        p = f"decoder.layers.{i}."
        for attn in ("self_attn", "encoder_attn"):
            a = p + attn + "."
            y = _ln(w, x, p + attn + "_layer_norm")
            q = _heads(_linear(w, y, a + "q_proj"), 4)
            if attn == "self_attn":
                kv = _kv(w, y, a)
                if prior:
                    kv = tuple(
                        torch.cat((old.index_select(0, parents), new), 2)
                        for old, new in zip(prior[i], kv)
                    )
                cache.append(kv)
            else:
                kv = encoded
            x = x + _linear(w, _attention(q, *kv), a + "out_proj")
        y = _ln(w, x, p + "final_layer_norm")
        x = x + _linear(w, F.relu(_linear(w, y, p + "fc1")), p + "fc2")
    return _ln(w, x[:, 0], "decoder.layer_norm"), cache
