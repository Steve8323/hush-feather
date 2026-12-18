"""Generate timed drafts from the two visual readers."""

import predict, batch
from clock_ctc import align
from overlap import vote
import hush_consensus as hc

SPANS = [(max(0, s - 150), s, s + 75, min(1500, s + 150)) for s in range(0, 1500, 75)]


def timed(reader, lp, span, text):
    l, a, b, r = span
    text = " ".join(text.upper().replace("’", "'").split())
    ids = reader.tokenize(text) if text else ()
    # A token unseen by USR may still have a safe blank-free alignment by
    # substituting the unknown piece for that word, never for its text.
    chunks = [reader.tokenize(word) or (1,) for word in text.split()]
    ext = tuple(t for chunk in chunks for t in chunk)
    if ids is None:
        ids = ext
    if tuple(ids) != ext:
        raise ValueError("token grouping")
    bounds = align(lp, ids)
    marks = []
    i = 0
    for word, chunk in zip(text.split(), chunks, strict=True):
        left, right = bounds[i][0], bounds[i + len(chunk) - 1][1]
        mid = round(l / 25 + (left + right) * (r - l) / (50 * len(lp)), 6)
        marks.append(dict(word=word, mid=mid))
        i += len(chunk)
    commit = " ".join(w["word"] for w in marks if a / 25 <= w["mid"] < b / 25)
    return dict(
        start=l / 25,
        commit_start=a / 25,
        commit_end=b / 25,
        end=r / 25,
        text=text,
        commit=commit,
        words=marks,
    )


def decode(reader, items):
    zs = [batch._encode(reader, item["lip"]) for item in items]
    hypotheses = reader.search.search(
        reader.model, reader.vocab, zs, width=40, shortlist=60, nbest=10
    )
    routed = [
        (it, z, usr, predict.early(usr)[1])
        for it, z, usr in zip(items, zs, hypotheses, strict=True)
    ]
    # Generate both complementary drafts for the editor even when the compact
    # decision exits early. Its own text is still computed by predict.decision.
    out = []
    for (it, z, usr, conf), (fw, gap) in zip(routed, batch._forward(reader, routed), strict=True):
        hc._distance.cache_clear()
        lp = reader.model.ctc_v.ctc_lo(z).float().log_softmax(-1).cpu().numpy()
        rev = None if conf >= 0.90 else batch._reverse(reader, z, fw["beam"])
        blend = predict.decision(usr, fw, rev)
        texts = dict(blend=blend, usr=usr[0]["text"], flare=fw["beam"][0]["text"])
        import feather_alt

        clocks = {k: timed(reader, lp, it["span"], v) for k, v in texts.items()}
        clocks["usr"]["bank"] = feather_alt.bank(usr, clocks["usr"], True)
        clocks["flare"]["bank"] = feather_alt.bank(fw["beam"], clocks["flare"])
        out.append((it["id"], clocks, conf, gap))
    return out
