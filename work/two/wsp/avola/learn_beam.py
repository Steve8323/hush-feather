"""Independent vectorized FLARE beam search. Preserve completion order and length penalty."""

from types import FunctionType
import torch
from torch.nn import functional as F
from . import learn_encoder as enc
from wsp.lips import flare as f


@torch.no_grad()
def decode(w, v, mem, lengths, k=8):
    b, t, _ = mem.shape
    d = mem.device
    e = w["decoder.embed_tokens.weight"]
    pos = enc._positions(e, t + 1)
    offsets = torch.arange(b, device=d)[:, None] * k
    ids = torch.full((b * k,), 2, device=d, dtype=torch.long)
    scores = e.new_full((b, k), -torch.inf)
    scores[:, 0] = 0
    mask = enc._valid(mem, lengths)
    cross = [f._kv(w, mem, f"decoder.layers.{i}.encoder_attn.") for i in range(6)]
    # Reuse the pinned original decoder while masking padding on cross attention.
    attn = iter(())

    def attention(q, key, val):
        if not next(attn):
            return f._attention(q, key, val)
        assert q.shape[2] == 1
        grouped = q.squeeze(2).unflatten(0, (b, k)).transpose(1, 2)
        return enc._attention(grouped, key, val, mask).reshape(b * k, 1, -1)

    step = FunctionType(f._step.__code__, dict(f._step.__globals__, _attention=attention))
    done = torch.zeros(b, device=d, dtype=torch.long)
    cache = parents = None
    hist = []
    for j in range(t + 1):
        attn = iter([False, True] * 6)
        y, cache = step(w, (e.index_select(0, ids) + pos[j])[:, None], cross, cache, parents)
        q = (
            F.linear(y, w["distilled.weight"]).log_softmax(-1).view(b, k, len(v))
            + scores[:, :, None]
        )
        q[:, :, :2] = -torch.inf
        if not j:
            q[:, :, 2] = -torch.inf
        q[:, :, 3:].masked_fill_((lengths <= j)[:, None, None], -torch.inf)
        vals, indices = q.flatten(1).topk(2 * k)
        end = (indices % len(v)) == 2
        complete = vals[:, :k].masked_fill(~end[:, :k], -torch.inf)
        done += complete.isfinite().sum(1)
        # Keep original ordering even on ties.
        ranks = torch.arange(2 * k, device=d)[None, :] + 2 * k * end.long()
        keep = ranks.topk(k, largest=False).indices
        scores = vals.gather(1, keep)
        chosen = indices.gather(1, keep)
        parent = chosen // len(v)
        parents = (parent + offsets).flatten()
        ids = (chosen % len(v)).flatten()
        hist.append(torch.stack((complete, indices[:, :k] // len(v), parent, ids.view(b, k))))
        if j % 5 == 4 and bool((done >= k).all()):
            break
    h = torch.stack(hist).cpu().numpy()
    rows = []
    for i, n in enumerate(lengths.tolist()):
        live = [()] * k
        complete = []
        for j, (cost, prev, parent, tok) in enumerate(h[:, :, i, :]):
            for a, p in zip(cost, prev):
                if a > -float("inf"):
                    complete.append((float(a) / (j + 1), live[int(p)], j == n))
            if len(complete) >= k or j == n:
                break
            live = [live[int(p)] + (int(u),) for p, u in zip(parent, tok)]
        unique = {}
        for score, seq, capped in sorted(complete[:k], key=lambda x: -x[0]):
            text = "".join(v[o] for o in seq).replace("▁", " ").strip()
            unique.setdefault(
                text, dict(text=text, score=score, n=len(seq) + 1, ids=list(seq), capped=capped)
            )
        if not unique:
            raise RuntimeError("No completed hypothesis")
        rows.append(list(unique.values()))
    return rows
