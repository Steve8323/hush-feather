"""Standard-library checks for the published count tables and measurements."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import intervals


class WordCounts(unittest.TestCase):
    def test_pooled_and_panels(self):
        groups = intervals.check()
        overall = groups["pooled"]
        self.assertEqual((overall["minutes"], overall["words"]), (54, 8326))
        self.assertEqual(groups["development"]["words"], 4665)
        self.assertEqual(groups["additional"]["words"], 3661)
        self.assertEqual(overall["totals"]["pocket_plus"]["errors"], 1286)
        self.assertEqual(overall["totals"]["default"]["errors"], 1340)
        self.assertEqual(overall["totals"]["distilled"]["errors"], 1351)
        self.assertEqual(overall["paired"]["default_vs_nano_5"]["ties"], 54)
        self.assertEqual(overall["paired"]["distilled_raw_vs_default_raw"]["delta_errors"], -11)
        self.assertEqual(overall["paired"]["distilled_vs_default"]["delta_errors"], 11)

    def test_memory_scope(self):
        run = json.loads((intervals.ROOT / "run.json").read_text(encoding="utf-8"))
        mem = run["memory"]
        self.assertEqual(mem["peak_allocated_bytes"], 2908073984)
        self.assertGreaterEqual(mem["peak_reserved_bytes"], mem["peak_allocated_bytes"])
        self.assertEqual(mem["peak_device_sampled_bytes"], 3686137856)
        reduction = 100 * (1 - mem["peak_allocated_bytes"] / mem["nano_5_allocated_bytes"])
        self.assertEqual(mem["allocation_reduction_pct"], round(reduction, 4))
        self.assertEqual(run["matched_input_minutes"], run["groups"]["pooled"]["minutes"])

    def test_reject_bad_counts(self):
        with (intervals.ROOT / "benchmarks.csv").open(encoding="utf-8", newline="") as fp:
            rows = list(csv.DictReader(fp))
        invalid = [
            rows[:-1],
            rows + [rows[0]],
            [dict(rows[0], words=1)] + rows[1:],
            [dict(rows[0], errors=1234)] + rows[1:],
            [dict(rows[0], panel="additional")] + rows[1:],
            # Internally consistent edit counts still need to match the aggregate.
            [dict(rows[0], insertions=int(rows[0]["insertions"]) + 1,
                  errors=int(rows[0]["errors"]) + 1)] + rows[1:],
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.csv"
            for i, data in enumerate(invalid):
                with self.subTest(case=i):
                    with path.open("w", encoding="utf-8", newline="") as fp:
                        writer = csv.DictWriter(fp, intervals.HEADER)
                        writer.writeheader()
                        writer.writerows(data)
                    with self.assertRaises(ValueError):
                        intervals.check(csv_path=path)


if __name__ == "__main__":
    unittest.main()
