"""Check Hush word error rates and paired differences from anonymized counts.

python3 -SB intervals.py --check
python3 -B intervals.py --check --resample   # also replay the intervals with NumPy
python3 -SB intervals.py                    # print a summary CSV

benchmarks.csv has one row per minute and system. A minute number only joins
paired outcomes in this file. Panel and style form the sampling strata. Each
row counts reference words, substitutions, deletions, insertions and total
errors. Never add the reference words across systems. Pool counts first and
then divide. run.json stores measurements, group totals and paired comparisons
in percentage points. Positive differences mean more errors in the first arm.

Both panels saw earlier experiments. The default was selected on development
minutes. The six summaries describe the same 54 English minutes by panel,
combined and by style. Speakers spoke aloud with audio excluded from model
input. These checks verify count arithmetic. They cannot reconstruct video,
establish unseen performance or measure deliberately silent mouthing.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PANELS = ("development", "additional")
STYLES = ("addresses", "monologues", "conversations")
SYSTEMS = ("pocket_plus", "nano_5", "default", "distilled", "default_raw",
           "distilled_raw", "default_expanded", "distilled_expanded")
PAIRS = (("default", "pocket_plus"), ("default", "nano_5"),
         ("distilled", "default"), ("distilled", "pocket_plus"),
         ("distilled_raw", "default_raw"), ("default_expanded", "default"))
EDITS = ("substitutions", "deletions", "insertions", "errors")
HEADER = ("minute", "panel", "style", "system", "words", *EDITS)
DRAWS, SEED = 20_000, 181226


def read_counts(path):
    """Require one complete paired observation per minute and the original strata."""
    minutes = {}
    with path.open(encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError("Unexpected counts header")
        for line, row in enumerate(reader, 2):
            if None in row or any(not v for v in row.values()):
                raise ValueError(f"Malformed counts on line {line}")
            key, words = int(row["minute"]), int(row["words"])
            panel, style = row["panel"], row["style"]
            system = row["system"]
            if panel not in PANELS or style not in STYLES or system not in SYSTEMS:
                raise ValueError(f"Unknown label on line {line}")
            labels = (panel, style, words)
            meta, counts = minutes.setdefault(key, (labels, {}))
            if labels != meta or system in counts:
                raise ValueError(f"Unpaired or duplicate row on line {line}")
            sub, delete, insert, errors = (int(row[k]) for k in EDITS)
            if (words <= 0 or min(sub, delete, insert) < 0 or sub + delete > words
                    or sub + delete + insert != errors):
                raise ValueError(f"Impossible edit count on line {line}")
            counts[system] = dict(zip(EDITS, (sub, delete, insert, errors)))
    if sorted(minutes) != list(range(1, 55)) or any(
            set(counts) != set(SYSTEMS) for _, counts in minutes.values()):
        raise ValueError("Incomplete paired minutes")
    rows = [minutes[i] for i in sorted(minutes)]
    sizes = [sum(meta[:2] == (p, s) for meta, _ in rows) for p in PANELS for s in STYLES]
    if sizes != [10, 10, 10, 6, 6, 12]:
        raise ValueError("Unexpected panel or style sizes")
    return rows


def paired_intervals(rows):
    """Replay the original paired minute bootstrap in stable stratum order."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    denominator = np.zeros(DRAWS)
    numerators = np.zeros((len(PAIRS), DRAWS))
    for panel in PANELS:
        for style in STYLES:
            block = [(meta[2], counts) for meta, counts in rows if meta[:2] == (panel, style)]
            if not block:
                continue
            indices = rng.integers(len(block), size=(DRAWS, len(block)))
            denominator += np.array([w for w, _ in block])[indices].sum(axis=1)
            for i, (a, b) in enumerate(PAIRS):
                delta = [c[a]["errors"] - c[b]["errors"] for _, c in block]
                numerators[i] += np.array(delta)[indices].sum(axis=1)
    return np.percentile(100 * numerators / denominator, [2.5, 97.5], axis=1).T.round(4).tolist()


def summarize(rows, resample=False):
    groups = {}
    for key in (*PANELS, "pooled", *STYLES):
        group = [(m, c) for m, c in rows if key == "pooled" or key in m[:2]]
        words = sum(m[2] for m, _ in group)
        totals, paired = {}, {}
        for system in SYSTEMS:
            counts = {field: sum(c[system][field] for _, c in group) for field in EDITS}
            totals[system] = dict(counts, wer_pct=round(100 * counts["errors"] / words, 4))
        if resample:
            intervals = paired_intervals(group)
        for i, (a, b) in enumerate(PAIRS):
            deltas = [c[a]["errors"] - c[b]["errors"] for _, c in group]
            pair = dict(delta_errors=sum(deltas), points=round(100 * sum(deltas) / words, 4),
                        wins=sum(x < 0 for x in deltas), ties=deltas.count(0),
                        losses=sum(x > 0 for x in deltas))
            if resample:
                pair["ci95_points"] = intervals[i]
            paired[f"{a}_vs_{b}"] = pair
        groups[key] = dict(minutes=len(group), words=words, totals=totals, paired=paired)
    return groups


def check(csv_path=ROOT / "benchmarks.csv", record_path=ROOT / "run.json", resample=False):
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (record["bootstrap"]["draws"], record["bootstrap"]["seed"]) != (DRAWS, SEED):
        raise ValueError("Bootstrap configuration mismatch")
    expected = record["groups"]
    if not resample:
        for group in expected.values():
            for pair in group["paired"].values():
                low, high = pair.pop("ci95_points")
                if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                    raise ValueError("Invalid saved interval")
    actual = summarize(read_counts(csv_path), resample)
    if actual != expected:
        raise ValueError("Mismatch between counts and measurement record")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare summaries to run.json")
    parser.add_argument("--resample", action="store_true", help="recreate the paired bootstrap intervals with NumPy")
    args = parser.parse_args()
    if args.resample and not args.check:
        parser.error("use --resample with --check")
    if args.check:
        check(resample=args.resample)
        print("Checked 54 paired minutes and six summaries." +
              (" Reproduced 36 paired intervals." if args.resample else " Saved intervals were not resampled."))
    else:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["subset", "system", "minutes", "words", *EDITS, "wer_pct"])
        for key, group in summarize(read_counts(ROOT / "benchmarks.csv")).items():
            for system, values in group["totals"].items():
                writer.writerow([key, system, group["minutes"], group["words"],
                                 *(values[name] for name in EDITS), f"{values['wer_pct']:.4f}"])


if __name__ == "__main__":
    main()
