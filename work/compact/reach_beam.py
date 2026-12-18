"""Additional reflected reading. Save alternatives before winner selection."""

import numpy as np

# Nine-second centered clips, instead of the 12 s asymmetric or 6.12 s centered views.
SPANS = [(max(0, i - 75), i, i + 75, min(1500, i + 150)) for i in range(0, 1500, 75)]


def run(reader, lip, face):
    import batch
    from minute_gpu import timed, vote

    fw, w = reader.fw, reader.tuned
    torch = fw.torch
    samples = [
        dict(
            id=i,
            span=s,
            lip=lip[s[0] : s[-1], :, ::-1].copy(),
            face=face[s[0] : s[-1], :, ::-1].copy(),
        )
        for i, s in enumerate(SPANS)
    ]
    records = {}
    for items in batch._buckets(samples, 5):
        lengths = torch.tensor([len(u["lip"]) for u in items], device="cuda")
        n = max(len(u["lip"]) for u in items)

        def pad(field):
            return np.stack(
                [np.pad(u[field], ((0, n - len(u[field])), (0, 0), (0, 0))) for u in items]
            )

        mem = fw.enc.memory_batch(
            w, fw.enc.cache_batch(w, pad("face"), pad("lip"), lengths), lengths
        )
        groups = fw.learn_beam.decode(w, reader.symbols, mem, lengths, k=24)
        for item, group in zip(items, groups, strict=True):
            z = batch._encode(reader, item["lip"])
            beam = [fw.packed(reader.symbols, h) for h in group]
            rev = batch._reverse(reader, z, beam)
            lp = reader.model.ctc_v.ctc_lo(z).float().log_softmax(-1).cpu().numpy()
            rows = []
            for h, r in zip(beam, rev, strict=True):
                if not r:
                    continue
                score = h["score"] + 0.24 * (0.55 * r["ctc"] + 0.45 * r["decoder"]) / max(
                    1, r["tokens"]
                )
                rows.append(
                    {
                        "text": " ".join(h["text"].upper().replace("’", "'").split()),
                        "tokens": h["n"],
                        "score": score,
                    }
                )
            if not rows:
                raise ValueError("No scorable candidate")
            rows.sort(key=lambda x: -x["score"])
            top = timed(reader, lp, item["span"], rows[0]["text"])
            top["alternatives"] = rows
            records[item["id"]] = top
    wins = [records[i] for i in range(len(SPANS))]
    return dict(
        windows=wins, vote=vote(wins), draft=" ".join(x["commit"] for x in wins if x["commit"])
    )
