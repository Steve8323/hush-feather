"""Pocket Plus correction with one already loaded CUDA masked language model.

The input is a mapping of IDs to reach_evidence.evidence results. The caller
owns the model and tokenizer. infer enriches the slots in place. Use
reach_final.decide(enriched[key], reflected_mix) for the original decisions.
"""

from functools import lru_cache
from pathlib import Path
import time

from reach_final import shapes
from reach_lm import rows
from pocket_mask import compatible, dictionary


_SPECIAL = {
    "bert": (101, 102, 103, 0, 100),
    "roberta": (0, 2, 50264, 1, 3),
}


def _ids_for(kind, tok):
    if kind not in _SPECIAL:
        raise ValueError("Use bert or roberta")
    symbol = "[MASK]" if kind == "bert" else "<mask>"
    if tok.token_to_id(symbol) != _SPECIAL[kind][2]:
        raise ValueError("Tokenizer does not match " + kind)

    @lru_cache(maxsize=60000)
    def ids(text):
        if kind == "roberta":
            text = "".join(" " + (w if w == "I" else w.lower()) for w in text.split())
        return tuple(tok.encode(text, add_special_tokens=False).ids)

    return ids


def _word_table(row, top, kind, ids, tok, lex):
    """Keep the same one-token candidates and viseme proposals as pocket_phrase."""
    candidates = [row["w"], *row["counts"]]
    for idx in top:
        token = tok.id_to_token(idx)
        if not token:
            continue
        if kind == "roberta":
            if not token.startswith("Ġ"):
                continue
            token = token[1:]
        word = token.upper()
        if word.isascii() and word.isalpha() and compatible(row["w"], word, lex):
            candidates.append(word)
    table = {}
    for word in candidates:
        pieces = ids(word)
        if word and len(pieces) == 1 and pieces[0] not in (0, 1, 2, 3, _SPECIAL[kind][-1]):
            table[word] = pieces[0]
    return table


def _plan(entries, ids, unk):
    """Index shared masks for a proposed span and the words either side of it."""
    queries = {}
    lookups = []

    def request(left, target, right):
        if not target or unk in target or len(target) > 5:
            return []
        locations = []
        for i, token in enumerate(target):
            key = ((left + target[:i])[-24:], len(target) - i, right[:24])
            if key not in queries:
                queries[key] = len(lookups)
                lookups.append({})
            n = queries[key]
            lookups[n][token] = None
            locations.append((n, token))
        return locations

    plans = []
    for entry in entries:
        w = entry["w"]
        options = sorted(set(entry["counts"]) - {w})
        if not options:
            continue
        a, b = entry["left"], entry["right"]
        left, right = ids(" ".join(a)), ids(" ".join(b))
        prefix, before = ids(" ".join(a[:-1])), ids(" ".join(a[-1:]))
        after, suffix = ids(" ".join(b[:1])), ids(" ".join(b[1:]))
        table = {}
        for candidate in [w] + options:
            target = ids(candidate)
            table[candidate] = (
                request(left, target, right),
                request(prefix, before, target + right),
                request(left + target, after, suffix),
            )
        plans.append((entry, table))
    return list(queries), lookups, plans


def _attach(data, entries, plans, lookups, lex):
    # The original decision code iterates span_bert, and shapes intersects
    # both direct-score tables. Share aliases for those interfaces. The
    # average of identical margins is the single-model margin.
    for entry, plan in plans:
        entry["spans"] = {
            v: [[lookups[q][piece] for q, piece in part] for part in parts]
            for v, parts in plan.items()
        }
    for entry in entries:
        lm = {}
        if "direct" in entry:
            lm["bert"] = lm["roberta"] = entry["direct"]
        if "spans" in entry:
            lm["span_bert"] = lm["span_roberta"] = entry["spans"]
        entry["s"]["lm"] = lm
    for row in data.values():
        shapes(row, lex)


def infer(data, folder, kind, model, tok):
    """Return enriched data and single-model stats without loading any weights."""
    ids = _ids_for(kind, tok)
    import torch

    device = next(model.parameters()).device
    if device.type != "cuda" or not torch.version.cuda:
        raise RuntimeError("NVIDIA CUDA model required")
    if model.training:
        raise ValueError("Call model.eval() first")
    cls, sep, mask, pad, unk = _SPECIAL[kind]
    start = time.monotonic()
    lex = dictionary(Path(folder) / "cmudict.dict")
    entries = list(rows(data))
    words = [r for r in entries if r["w"]]

    def masked(batch, length):
        x = torch.tensor(
            [
                (cls,) + a + (mask,) * n + b + (sep,) + (pad,) * (length - len(a) - n - len(b))
                for a, n, b in batch
            ],
            device=device,
        )
        z = model.base_model(input_ids=x, attention_mask=x.ne(pad)).last_hidden_state
        offsets = torch.tensor([1 + len(a) for a, _, _ in batch], device=device)
        z = z[torch.arange(len(batch), device=device), offsets]
        head = model.cls if kind == "bert" else model.lm_head
        return head(z).float().log_softmax(-1)

    def gather(scores, indices):
        width = max(map(len, indices))
        idx = torch.tensor(
            [r + [0] * (width - len(r)) for r in indices], device=device, dtype=torch.long
        )
        values = scores.gather(1, idx)
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite masked scores")
        return values.tolist()

    with torch.inference_mode():
        for offset in range(0, len(words), 48):
            batch = words[offset : offset + 48]
            queries = [
                (ids(" ".join(r["left"]))[-30:], 1, ids(" ".join(r["right"]))[:30]) for r in batch
            ]
            scores = masked(queries, 61)
            tops = scores.topk(10).indices.tolist()
            tables = [
                _word_table(r, top, kind, ids, tok, lex) for r, top in zip(batch, tops, strict=True)
            ]
            probabilities = gather(scores, [list(t.values()) for t in tables])
            for r, table, values in zip(batch, tables, probabilities, strict=True):
                r["direct"] = dict(zip(table, values))
        queries, lookups, plans = _plan(entries, ids, unk)
        for offset in range(0, len(queries), 48):
            targets = lookups[offset : offset + 48]
            values = gather(masked(queries[offset : offset + 48], 53), [list(d) for d in targets])
            for table, probs in zip(targets, values, strict=True):
                table.update(zip(table, probs))
    _attach(data, entries, plans, lookups, lex)
    return data, dict(
        words=len(words),
        slots=len(entries),
        kind=kind,
        models=1,
        seconds=time.monotonic() - start,
        peak=torch.cuda.max_memory_allocated(device),
        **{kind: len(queries)}
    )
