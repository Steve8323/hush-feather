"""Face sidecar plus long and centered visual reads. No captions or audio."""

import numpy as np
import batch
from minute_gpu import SPANS, timed

SHORT = [(max(0, a - 39), a, b, min(1500, b + 39)) for l, a, b, r in SPANS]


def decode(reader, items, short):
    fw, w = reader.fw, reader.tuned
    torch = fw.torch
    lengths = torch.tensor([len(i["lip"]) for i in items], device="cuda")

    def collect(name):
        cols = [i[name] for i in items]
        n = max(map(len, cols))
        return np.stack([np.pad(x, ((0, n - len(x)), (0, 0), (0, 0))) for x in cols])

    cache = fw.enc.cache_batch(w, collect("face"), collect("lip"), lengths)
    mem = fw.enc.memory_batch(w, cache, lengths)
    groups = fw.learn_beam.decode(w, reader.symbols, mem, lengths, k=16)
    zs = [batch._encode(reader, item["lip"]) for item in items]
    if short:
        us = reader.search.search(reader.model, reader.vocab, zs, width=20, shortlist=40, nbest=3)
    for i, (it, z, group) in enumerate(zip(items, zs, groups, strict=True)):
        beam = [fw.packed(reader.symbols, h) for h in group]
        rev = batch._reverse(reader, z, beam)

        def rank(j):
            r = rev[j]
            return (
                beam[j]["score"]
                + 0.24 * (0.55 * r["ctc"] + 0.45 * r["decoder"]) / max(r["tokens"], 1)
                if r
                else -1e8
            )

        best = max(range(len(beam)), key=rank)
        lp = reader.model.ctc_v.ctc_lo(z).float().log_softmax(-1).cpu().numpy()
        texts = {"face": beam[0]["text"], "check": beam[best]["text"]}
        if short:
            texts["usr"] = us[i][0]["text"]
        import feather_alt

        clocks = {k: timed(reader, lp, it["span"], v) for k, v in texts.items()}
        clocks["face"]["bank"] = feather_alt.bank(beam, clocks["face"])
        yield it["id"], clocks
