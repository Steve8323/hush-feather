"""Length-bucketed single-view decoding. Only mouth pixels enter the readers."""

import math


def _buckets(items, size):
    # Keep similar durations together. Bound padded frame volume for long clips.
    work = sorted(items, key=lambda item: len(item["lip"]))
    block = []
    for item in work:
        if block and (len(block) >= size or (len(block) + 1) * len(item["lip"]) > 2048):
            yield block
            block = []
        block.append(item)
    if block:
        yield block


def _encode(reader, lip):
    # Keep the unpadded USR frontend exactly as in compact.predict.decode.
    x = reader.fw.torch.from_numpy(lip[:, 4:92, 4:92]).float() / 255.0
    return reader.model.encoder(xs_v=((x - 0.421) / 0.165)[None].cuda())[0]


def _targets(fw, symbols, groups, banks):
    # Like two.worker.cross_score but retain the owner of each parity example.
    indices, sequences, slots = [], [], []
    for i, (group, bank) in enumerate(zip(groups, banks, strict=True)):
        ids = [fw.enc.tokenize(symbols, h["text"]) for h in bank]
        for j, tokens in enumerate([*ids, group[0]["ids"]]):
            if tokens is None:
                continue
            indices.append(i)
            sequences.append([fw.enc.BOS, *tokens, fw.enc.EOS])
            slots.append((i, j, len(tokens) + 1))
    return indices, sequences, slots


def _scores(groups, banks, slots, sums):
    outputs = [[None] * len(bank) for bank in banks]
    gaps = [None] * len(banks)
    for (i, j, n), value in zip(slots, sums, strict=True):
        if not math.isfinite(value):
            raise ArithmeticError("Nonfinite FLARE score")
        if j == len(banks[i]):
            top = groups[i][0]
            gap = abs(value / n - top["score"])
            if top["n"] != n or not 0 <= gap < 0.001:
                raise ArithmeticError("FLARE decoding/forced-score disagreement")
            gaps[i] = gap
        else:
            outputs[i][j] = dict(logp=value, score=value / n, n=n, tokens=n - 1)
    if None in gaps:
        raise ArithmeticError("Missing per-clip FLARE check")
    return outputs, gaps


def _forward(reader, routed):
    reader._load_flare()
    fw, w, symbols = reader.fw, reader.tuned, reader.symbols
    torch, np = fw.torch, fw.np
    sizes = [len(item["lip"]) for item, _, _, _ in routed]
    batch = np.zeros((len(sizes), max(sizes), 96, 96), dtype=np.uint8)
    for i, (item, _, _, _) in enumerate(routed):
        batch[i, : sizes[i]] = item["lip"]
    lengths = torch.tensor(sizes, device="cuda")
    cache = fw.enc.cache_batch(w, None, batch, lengths)
    mem = fw.enc.memory_batch(w, cache, lengths)
    groups = fw.learn_beam.decode(w, symbols, mem, lengths, k=20)
    banks = [usr for _, _, usr, _ in routed]
    indices, sequences, slots = _targets(fw, symbols, groups, banks)
    # Single CPU-to-CUDA transfer for padded teacher-forcing IDs.
    width = max(map(len, sequences))
    y = torch.tensor([s + [fw.enc.PAD] * (width - len(s)) for s in sequences], device=mem.device)
    index = torch.tensor(indices, device=mem.device)
    logits = fw.enc.logits(w, mem.index_select(0, index), lengths.index_select(0, index), y)
    loss = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), y[:, 1:], ignore_index=fw.enc.PAD, reduction="none"
    )
    scores, gaps = _scores(groups, banks, slots, (-loss.sum(-1)).tolist())
    return [
        (dict(beam=[fw.packed(symbols, h) for h in group], usr=score), gap)
        for group, score, gap in zip(groups, scores, gaps, strict=True)
    ]


def _reverse(reader, z, beam):
    # Each CTC time axis is unpadded. Score distinct paths for this clip once.
    paths = []
    for h in beam:
        tokens = reader.tokenize(h["text"])
        if not tokens or len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:])) > len(z):
            tokens = None
        paths.append(tokens)
    possible = list(dict.fromkeys(s for s in paths if s is not None))
    if not possible:
        return [None] * len(paths)
    lp = reader.model.ctc_v.ctc_lo(z).float().log_softmax(-1)
    inverse = reader.rev.force(reader.model, z, lp, possible)
    return [inverse[p] if p is not None else None for p in paths]
