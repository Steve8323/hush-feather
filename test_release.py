import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from verify import verify, inventory, ROOT


class Files(unittest.TestCase):
    def test_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "example"
            dig = hashlib.sha256(b"correct").hexdigest()
            pins = inventory(dig + "  example")
            self.assertRaises(ValueError, verify, root, pins)
            path.write_bytes(b"correct")
            verify(root, pins)
            path.write_bytes(b"changed")
            self.assertRaises(ValueError, verify, root, pins)
            for invalid in ["../other", "/tmp/path", "x/../z", ""]:
                self.assertRaises(ValueError, inventory, dig + "  " + invalid)
            self.assertRaises(ValueError, inventory, (dig + "  file\n") * 2)

    def test_pins(self):
        import json

        config = json.loads((ROOT / "feather.json").read_text())
        pins = inventory((ROOT / "MODEL.sha256").read_text())
        path = ROOT / "model/manifest.json"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), config["manifest"])
        model = json.loads(path.read_text())
        for n in ("usr", "flare", "face", "lm"):
            self.assertEqual(pins[f"model/{n}.zst"], model[n]["sha256"])
        for n, pin in model["editor"].items():
            self.assertEqual(pins["model/" + n], pin)
        self.assertEqual(pins["head.pt"], config["sha256"])
        self.assertEqual((config["head"], config["editor"]), ("original", "standard"))


if __name__ == "__main__":
    unittest.main()
