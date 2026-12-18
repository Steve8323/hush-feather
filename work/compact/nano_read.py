"""One-minute, camera-only English lip reader. NVIDIA CUDA required."""

from pathlib import Path
from turn_read import clips
import pack, minute_gpu as mg, turn_gpu, batch
import nano_codec, reach_beam, nano_lm
from reach_evidence import evidence
from pocket_inputs import minute
from reach_final import decide
from reach_mix import mix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def visual(reader, side, lip, face):
    clips(lip, face, [])

    def collect(spans, mode):
        results = {}
        for block in batch._buckets(clips(lip, face, spans), 3 if mode == "mouth" else 5):
            if mode == "mouth":
                for idx, output, *_ in mg.decode(reader, block):
                    results[idx] = output
            else:
                results.update(turn_gpu.decode(reader, block, mode == "short"))
        ans = {}
        for name in results[0]:
            windows = [results[i][name] for i in range(len(spans))]
            ans[name if mode == "mouth" else mode + "_" + name] = dict(
                windows=windows,
                draft=" ".join(w["commit"] for w in windows if w["commit"]),
                vote=mg.vote(windows),
            )
        return ans

    for key in side:
        reader.tuned.pop(key, None)
    raw = collect(mg.SPANS, "mouth")
    reader.tuned.update(side)
    extra = collect(mg.SPANS, "long")
    extra.update(collect(turn_gpu.SHORT, "short"))
    mirror = reach_beam.run(reader, lip, face)
    inputs = minute(raw, extra)
    import feather_alt

    row = evidence(raw, extra, inputs, mirror)
    more = feather_alt.extra(raw, extra, row)
    return row, mix(raw, extra, mirror, weight=0.1), more
