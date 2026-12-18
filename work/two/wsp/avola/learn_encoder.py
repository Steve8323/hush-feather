"""Inference subset of the original FLARE cache, last block and causal scorer."""

from functools import lru_cache

import math

import numpy as np

import torch

from torch.nn import functional as F

from wsp.lips import flare as f

LAST = "encoder.layers.17."

DOWN = LAST + "mlp2.down_proj.weight"

KERNEL = LAST + "conv.net.4.conv.weight"

MODES = ("stock", "physics", "sharp", "smooth")

BOS, EOS, PAD = 2, 2, 1


@lru_cache(maxsize=3)
def _symbols(symbols):
    # Reuse one tuple per dictionary across the per-word cache.
    return symbols


@lru_cache(maxsize=3)
def _dictionary(vocab):
    if tuple(vocab[:4]) != ("<s>", "<pad>", "</s>", "<unk>"):
        raise ValueError("Expected the FLARE dictionary")
    pieces = {}
    for i, raw in enumerate(vocab[4:], 4):
        if raw and "<" not in raw and ">" not in raw:
            pieces.setdefault(raw.upper(), i)
    return pieces, max(map(len, pieces), default=0)


@lru_cache(maxsize=32768)
def _segment(vocab, word):
    """Prefer fewest pieces, then lowest total dictionary index, without UNK."""
    pieces, width = _dictionary(vocab)
    best = [None] * (len(word) + 1)
    best[0] = (0, 0, ())
    for start in range(len(word)):
        if best[start] is None:
            continue
        n, cost, prefix = best[start]
        for end in range(start + 1, min(start + width, len(word)) + 1):
            tok = pieces.get(word[start:end])
            if tok is not None:
                proposal = (n + 1, cost + tok, prefix + (tok,))
                if best[end] is None or proposal < best[end]:
                    best[end] = proposal
    if best[-1] is not None:
        return best[-1][2]


def tokenize(vocab, text):
    """Exact rendered-text segmentation. Not an external SentencePiece model."""
    words = text.replace("’", "'").upper().split()
    if not words:
        return None
    ids = []
    symbols = _symbols(tuple(vocab))
    for word in words:
        piece = _segment(symbols, "▁" + word)
        if piece is None:
            return None
        ids.extend(piece)
    if " ".join("".join(symbols[i] for i in ids).replace("▁", " ").upper().split()) != " ".join(
        words
    ):
        return None
    return ids


def _device(w):
    x = w[DOWN]
    if not x.is_cuda or not torch.version.cuda:
        raise RuntimeError("NVIDIA CUDA required")
    return x.device


def _valid(x, lengths):
    return torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]


def _view(w, frames, view, mask):
    """Batch the original 3-D stem, then flatten independent spatial frames."""
    batch, steps = mask.shape
    if frames is None:
        return torch.zeros((batch, steps, 768), device=mask.device, dtype=w[DOWN].dtype)
    if isinstance(frames, np.ndarray):
        frames = np.ascontiguousarray(frames)
    frames = torch.as_tensor(frames, device=mask.device)
    if frames.dtype != torch.uint8 or frames.shape != (batch, steps, 96, 96):
        raise ValueError("Expected uint8 [B,T,96,96] crops")
    p = f"feature_extractor_video_{view}."
    s, trunk = p + "resnet.frontend3D.", p + "resnet.trunk."
    x = ((frames[:, :, 4:92, 4:92].float() / 255.0 - 0.421) / 0.165).to(w[DOWN].dtype)
    # Padding is zero in normalized pixel space, exactly as in the single crop.
    x = x.masked_fill(~mask[:, :, None, None], 0.0)
    x = F.conv3d(x[:, None], w[s + "0.weight"], stride=(1, 4, 4), padding=(2, 0, 0))
    x = x.permute(0, 2, 3, 4, 1).flatten(0, 1)

    def trunk_tile(x):
        x = f._ln(w, x, s + "1", 1e-6)
        for i in range(4):
            if i:
                d = trunk + f"downsample_layers.{i}."
                x = f._ln(w, x, d + "0", 1e-6).movedim(-1, 1)
                x = F.conv2d(
                    x, w[d + "1.weight"], w[d + "1.bias"], stride=2, padding=int(i == 2)
                ).movedim(1, -1)
            for j in range(2):
                b = trunk + f"stages.{i}.{j}."
                kernel = w[b + "dwconv.weight"]
                y = F.conv2d(
                    x.movedim(-1, 1),
                    kernel,
                    w[b + "dwconv.bias"],
                    padding=kernel.shape[-1] // 2,
                    groups=kernel.shape[0],
                ).movedim(1, -1)
                y = F.gelu(f._linear(w, f._ln(w, y, b + "norm", 1e-6), b + "pwconv1"))
                x = x + w[b + "gamma"] * f._linear(w, y, b + "pwconv2")
        x = f._ln(w, x.mean((1, 2)), trunk + "norm", 1e-6)
        return x

    x = torch.cat([trunk_tile(tile) for tile in x.split(96)], dim=0)
    return f._linear(w, x.unflatten(0, (batch, steps)), p + "proj")


def _attention(q, k, v, mask):
    h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
    return h.transpose(1, 2).flatten(-2)


def _kernel(kernel, mode):
    if mode in ("stock", "physics"):
        return kernel
    if mode not in ("sharp", "smooth"):
        raise ValueError("Unsupported visual mode")
    # Three-tap binomial diffusion with replicated ends. Each 15-tap kernel
    # retains its sum. The two equally sized interventions have opposite signs.
    z = F.pad(kernel, (1, 1), mode="replicate")
    change = 0.25 * ((kernel - z[..., :-2]) + (kernel - z[..., 2:]))
    return kernel + (0.35 if mode == "sharp" else -0.35) * change


def _physics(x, mask):
    # Second-order inverse of a one-frame box exposure. Apply only where
    # adjacent feature velocities are coherent. Short reversals indicate jitter.
    left = x[:, 1:-1] - x[:, :-2]
    right = x[:, 2:] - x[:, 1:-1]
    coherence = (left * right).sum(-1, keepdim=True).clamp_min(0)
    energy = (left.square() + right.square()).sum(-1, keepdim=True)
    scale = (coherence / energy.clamp_min(1e-8)) / 12.0
    delta = ((left - right) * scale).masked_fill(~mask[:, 2:, None], 0.0)
    return x + F.pad(delta, (0, 0, 1, 1))


def _tail(w, x, p, mask, adapter=None, mode="stock"):
    if mode == "physics" and x.shape[1] >= 3:
        x = _physics(x, mask)
    c = p + "conv.net."
    y = F.glu(f._linear(w, f._rms(w, x, c + "0"), c + "1"), dim=-1)
    # Mask before the depthwise convolution so no padded GLU bias leaks back.
    y = y.masked_fill(~mask[..., None], 0.0)
    kernel = _kernel(w[c + "4.conv.weight"], mode)
    y = F.conv1d(y.transpose(1, 2), kernel, w[c + "4.conv.bias"], padding=7, groups=768).transpose(
        1, 2
    )
    x = x + f._linear(w, F.silu(f._rms(w, y, c + "6")), c + "8")
    z = f._rms(w, x, p + "input_layernorm3")
    m = p + "mlp2."
    gated = F.silu(f._linear(w, z, m + "gate_proj")) * f._linear(w, z, m + "up_proj")
    projected = f._linear(w, gated, m + "down_proj")
    if adapter is not None:
        projected = projected + adapter(gated)
    h = f._rms(w, x + 0.5 * projected, p + "post_layernorm")
    return h.masked_fill(~mask[..., None], 0.0)


@torch.no_grad()
def cache_batch(w, face, lip, lengths):
    """Batch equal or right-padded crops into [B,T,768]. Use length buckets."""
    dev = _device(w)
    batch, steps = lip.shape[:2]
    if not (batch > 0 and 1 <= steps <= 2047):
        raise ValueError("Invalid batch or frame count")
    lengths = torch.as_tensor(lengths, dtype=torch.long, device=dev)
    if lengths.shape != (batch,):
        raise ValueError("Expected a length for each clip")
    mask = torch.arange(steps, device=dev)[None, :] < lengths[:, None]
    a = _view(w, None, "audio", mask)
    face_features = _view(w, face, "face", mask)
    lip_features = _view(w, lip, "lip", mask)
    joined = f._ln(w, torch.cat((a, face_features, lip_features), -1), "layer_norm")
    x = f._linear(w, joined, "post_extract_proj")
    inv = 1.0 / (1e6 ** (torch.arange(0, 64, 2, device=dev).float() / 64))
    phase = torch.outer(torch.arange(steps, device=dev).float(), inv).repeat(1, 2)
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)

    def rotate(q):
        a, b = q.chunk(2, -1)
        return q * cos + torch.cat((-b, a), -1) * sin

    for i in range(18):
        p = f"encoder.layers.{i}."
        x = x + 0.5 * f._mlp(w, f._rms(w, x, p + "input_layernorm1"), p + "mlp1")
        y = f._rms(w, x, p + "input_layernorm2")
        a = p + "self_attn."
        q = rotate(f._heads(f._linear(w, y, a + "q_proj"), 12))
        k = rotate(f._heads(f._linear(w, y, a + "k_proj"), 2))
        v = f._heads(f._linear(w, y, a + "v_proj"), 2)
        y = _attention(q, k.repeat_interleave(6, 1), v.repeat_interleave(6, 1), mask)
        x = x + f._linear(w, y, a + "o_proj")
        if i != 17:
            x = _tail(w, x, p, mask)
    return x.masked_fill(~mask[..., None], 0.0)


def memory_batch(w, x, lengths, adapter=None, mode="stock"):
    """Finish a padded cache batch. For cross attention use the same lengths."""
    if x.device != _device(w) or x.ndim != 3 or x.shape[-1] != 768:
        raise ValueError("Expected [B,T,768] on the model's CUDA device")
    if lengths.device != x.device or lengths.shape != x.shape[:1]:
        raise ValueError("Expected CUDA frame lengths [B]")
    return _tail(w, x.to(w[DOWN].dtype), LAST, _valid(x, lengths), adapter, mode)


def _positions(emb, n):
    freq = torch.exp(torch.arange(384, device=emb.device) * (-math.log(10000.0) / 383))
    phase = torch.arange(2, n + 2, device=emb.device)[:, None] * freq
    return torch.cat((phase.sin(), phase.cos()), -1).to(emb.dtype)


def logits(w, encoded, lengths, decoder_input_ids):
    """Causal parallel decoder, with all targets shifted right by one position."""
    emb = w["decoder.embed_tokens.weight"]
    ids = decoder_input_ids[:, :-1]
    x = F.embedding(ids, emb) + _positions(emb, ids.shape[1])[None]
    mask = _valid(encoded, lengths)
    for i in range(6):
        p = f"decoder.layers.{i}."
        for attn in ("self_attn", "encoder_attn"):
            a = p + attn + "."
            y = f._ln(w, x, p + attn + "_layer_norm")
            q = f._heads(f._linear(w, y, a + "q_proj"), 4)
            if attn == "self_attn":
                kv = f._kv(w, y, a)
                y = F.scaled_dot_product_attention(q, *kv, is_causal=True)
                y = y.transpose(1, 2).flatten(-2)
            else:
                y = _attention(q, *f._kv(w, encoded, a), mask)
            x = x + f._linear(w, y, a + "out_proj")
        y = f._ln(w, x, p + "final_layer_norm")
        x = x + f._linear(w, F.relu(f._linear(w, y, p + "fc1")), p + "fc2")
    return F.linear(f._ln(w, x, "decoder.layer_norm"), w["distilled.weight"])
