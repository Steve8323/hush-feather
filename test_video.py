"""Metadata checks only. No native libraries, face detector, camera or network."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import prepare_video as video


class VideoContract(unittest.TestCase):
    def test_clock(self):
        frame = Fraction(1, 1000)
        for i in range(1500):
            video.validate_time(i, 40*i, frame, False)
        for i, pts, base, corrupt in [(0, None, frame, False), (0, 12, frame, False),
                                      (1, 45, frame, False), (2, 80, None, False),
                                      (2, 80, frame, True), (1500, 60000, frame, False)]:
            with self.assertRaises(ValueError):
                video.validate_time(i, pts, base, corrupt)

    def test_probes(self):
        ids = video.probe_indices(125)
        self.assertEqual(ids, [*range(0, 125, 3), 124])
        self.assertEqual(len(ids), 43)
        values = [i if i in ids else None for i in range(125)]
        values[3] = None
        self.assertEqual(video.interpolate(values), list(range(125)))
        values[6] = None
        with self.assertRaises(ValueError):
            video.interpolate(values)
        with self.assertRaises(ValueError):
            video.interpolate([None] * 125)

    def test_low_coverage(self):
        ids = video.probe_indices(125)
        values = [i if i in ids else None for i in range(125)]
        for i in ids[1:20:2]:
            values[i] = None
        with self.assertRaises(ValueError):
            video.interpolate(values)

    def test_wrong_asset_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "yunet.onnx").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                video.assets(root)


if __name__ == "__main__":
    unittest.main()
