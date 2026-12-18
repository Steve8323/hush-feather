"""CUDA USR2.0 visual search, matched to the local ESPnet fork in match_gpu.

No LM or length normalization. Use the visual output projection, preselect
tokens by decoder score alone, score EOS even outside the shortlist, and let
endings consume beam slots before removing them. This is a numerical port,
not a bitwise-equivalence claim. Inputs are unpadded [time, channel] states.
"""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import usr_prefix as ctc


def _heads(x, a):
    return x.unflatten(-1, (a.h, a.d_k)).transpose(1, 2)


def _cross(decoder, x):
    # The memory is identical for all beams. Treat beams as parallel queries
    # instead of projecting or expanding the memory per beam at every step.
    if decoder.proj_decoder is not None:
        x = decoder.proj_decoder(x)
    result = []
    for layer in decoder.decoders:
        a = layer.src_attn
        result.append((_heads(a.linear_k(x), a), _heads(a.linear_v(x), a)))
    return result


def _step(decoder, token, pos, width, cross, mask, cache):
    """One cached causal query per live path. Mutates the layer KV list."""
    batch = mask.shape[0]
    x = decoder.embed[0](token) * decoder.embed[1].xscale + pos
    for i, layer in enumerate(decoder.decoders):
        a = layer.self_attn
        y = layer.norm1(x)[:, None, :]
        q, k, v = a.forward_qkv(y, y, y)
        if cache[i] is not None:
            old_k, old_v = cache[i]
            k = torch.cat((old_k, k), 2)
            v = torch.cat((old_v, v), 2)
        cache[i] = (k, v)
        h = F.scaled_dot_product_attention(q, k, v)
        x = x + a.linear_out(h.squeeze(2).flatten(1))
        a = layer.src_attn
        q = _heads(a.linear_q(layer.norm2(x)).view(batch, width, -1), a)
        h = F.scaled_dot_product_attention(q, *cross[i], attn_mask=mask)
        x = x + a.linear_out(h.transpose(1, 2).reshape_as(x))
        x = x + layer.feed_forward(layer.norm3(x))
    return decoder.out_layer_v(decoder.after_norm(x)).float().log_softmax(-1)


@torch.inference_mode()
def search(model, vocab, encoded, *, width=40, shortlist=60, nbest=10):
    """Return per-clip unique transcripts, ranked by raw joint log score.

    The beam is shared by continuations and endings within a clip only.
    Return up to nbest distinct completed transcripts, never manufactured
    alternatives. A true empty winning hypothesis is preserved.
    """
    if not encoded:
        return []
    if model.training or not torch.version.cuda:
        raise ValueError("Expected the USR2 model in eval mode on NVIDIA CUDA")
    if any(t.ndim != 2 or not t.is_cuda or len(t) == 0 for t in encoded):
        raise ValueError("Expected nonempty CUDA [T,C] features")
    if not 1 <= width <= shortlist <= len(vocab) or nbest < 1:
        raise ValueError("Bad search width, shortlist or nbest")
    decoder = model.decoder
    memory = pad_sequence(encoded, batch_first=True)
    batch, time = memory.shape[:2]
    dev = memory.device
    lengths = torch.tensor([len(z) for z in encoded], device=dev)
    valid = torch.arange(time, device=dev)[None, :] < lengths[:, None]
    mask = valid[:, None, None, :]
    eos = len(vocab) - 1
    frames = model.ctc_v.ctc_lo(memory).float().log_softmax(-1)
    frames.masked_fill_(~valid[:, :, None], -1e4)
    frames[:, :, 0].masked_fill_(~valid, 0.0)
    frames = frames.transpose(1, 2).contiguous()
    cross = _cross(decoder, memory)
    decoder.embed[1].extend_pe(memory)
    positions = decoder.embed[1].pe
    cache = [None] * len(cross)

    clips = torch.arange(batch, device=dev).repeat_interleave(width)
    limits = lengths.index_select(0, clips)
    blank = frames[clips, 0]
    state = ctc.initial(blank)
    prefix = blank.new_zeros(len(clips))
    token = torch.full_like(clips, eos)
    need = torch.zeros_like(clips)
    neg = -float("inf")
    live = blank.new_full((len(clips),), neg)
    live[::width] = 0.0
    seq = token.new_empty((len(clips), 0))
    capacity = max(width, nbest * 4)
    scores = blank.new_full((batch, capacity), neg)
    bank = token.new_empty((batch, capacity, 0))
    base = torch.arange(batch, device=dev)[:, None] * width
    for step in range(time):
        logp = _step(decoder, token, positions[:, step], width, cross, mask, cache)
        # This shortlist precedes blank/EOS exclusion, as in ESPnet.
        att, ids = logp.topk(shortlist, dim=-1)
        mass = ctc.next_mass(state, token, ids, frames[clips[:, None], ids], step == 0)
        duration = need[:, None] + 1 + (token[:, None] == ids).long()
        candidates = live[:, None] + (0.9 * att + 0.1 * (mass - prefix[:, None]))
        candidates.masked_fill_((ids == 0) | (ids == eos) | (duration > limits[:, None]), neg)
        end = live + (0.9 * logp[:, eos] + 0.1 * (ctc.finish(state) - prefix))
        combined = torch.cat((candidates, end[:, None]), dim=-1)
        value, chosen = combined.view(batch, -1).topk(width, dim=-1)
        parent = (base + chosen // (shortlist + 1)).flatten()
        col = chosen.flatten() % (shortlist + 1)
        is_end = col == shortlist
        slot = parent * shortlist + col.clamp_max(shortlist - 1)
        child = ids.flatten().index_select(0, slot).masked_fill(is_end, eos)
        seq = torch.cat((seq.index_select(0, parent), child[:, None]), dim=1)
        # maxlenratio=1: force EOS after the final expansion, without a
        # further decoder or CTC score. Preserve all earlier endings too.
        done = is_end | (step + 1 >= limits)
        final = value.masked_fill(~done.view(batch, width), neg)
        live = value.flatten().masked_fill(done, neg)
        scores, loc = torch.cat((scores, final), dim=1).topk(capacity, dim=1)
        pool = torch.cat((F.pad(bank, (0, 1)), seq.view(batch, width, -1)), dim=1)
        bank = pool.gather(1, loc[:, :, None].expand(-1, -1, step + 1))

        # Prefix probability upper-bounds all continuations. A full bank
        # below that bound is kept in play even when top-1 is already safe.
        if step + 1 == time or (
            step % 4 == 3 and bool((live.view(batch, width).amax(1) <= scores[:, -1]).all())
        ):
            break

        need = duration.flatten().index_select(0, slot)
        prefix = mass.flatten().index_select(0, slot)
        state = ctc.advance(
            tuple(x.index_select(0, parent) for x in state),
            token.index_select(0, parent),
            child,
            frames[clips, child],
            blank,
            step == 0,
        )
        token = child
        for i, (k, v) in enumerate(cache):
            cache[i] = (k.index_select(0, parent), v.index_select(0, parent))

    result = []
    for paths, values in zip(bank.cpu().tolist(), scores.cpu().tolist()):
        unique = {}
        for path, score in zip(paths, values):
            if score == neg:
                break
            text = "".join(vocab[i] for i in path if 0 < i < eos).replace("▁", " ").strip()
            unique.setdefault(text, dict(text=text, score=score))
            if len(unique) == nbest:
                break
        if not unique:
            raise RuntimeError("USR2 search yielded no completed path")
        result.append(list(unique.values()))
    return result
