"""Tests for the training interface. No models, tensors, GPU or imports of PyTorch."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from training.fit import SPLITS, SEEDS, check_split, gate, manifest


def clip(tag):
    return dict(id='clip-' + tag, session='session-' + tag, people=['a-' + tag, 'b-' + tag],
                lengths=[4, 2], **({} if tag == 'train' else dict(costs=[1, 0])))


class MetadataTests(unittest.TestCase):
    def test_overlap(self):
        for field in ('id', 'people', 'session'):
            with self.subTest(field=field):
                owners, seen = {}, set()
                train, dev = clip('train'), clip('dev')
                check_split([train], 'train', owners, seen)
                dev[field] = train[field]
                if field == 'people':
                    dev[field] = ['unseen', train[field][-1]]
                with self.assertRaises(ValueError):
                    check_split([dev], 'dev', owners, seen)

    def test_feature_alignment(self):
        shapes = dict(student=[6, 768], teacher=[6, 1000], labels=[6])

        def read(path, **kw):
            meta = {'clips': json.dumps([clip(Path(path).parent.name)])}
            return nullcontext(SimpleNamespace(
                metadata=lambda: meta, keys=shapes.keys,
                get_slice=lambda key: SimpleNamespace(get_shape=lambda: shapes[key])))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for key in SPLITS:
                (root / key).mkdir()
                (root / key / 'sample.safetensors').touch()
            self.assertEqual(set(manifest(root, read)), set(SPLITS))
            shapes['labels'][0] += 1
            with self.assertRaises(ValueError):
                manifest(root, read)

    def test_bad_paths(self):
        for data in [{'costs': [0, 0]}, {'lengths': []}, {'lengths': [1]*9},
                     {'lengths': [0]}, {'lengths': [True]}]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                check_split([clip('train') | data], 'train', {}, set())
        with self.assertRaises(ValueError):
            check_split([clip('dev') | {'costs': [1]}], 'dev', {}, set())

    def test_gate(self):
        report = {}
        for split in ['dev', 'validation']:
            arms = {name: {'path_kl': score} for name, score in
                    [('base', 0.03), ('hard', 0.02), ('soft', 0.01)]}
            arms.update({f'soft{s}': {'path_kl': 0.02} for s in SEEDS})
            report[split] = {'arms': arms}
        self.assertTrue(gate(report))
        report['dev']['arms']['hard']['path_kl'] = 0.01
        self.assertFalse(gate(report))
        report['dev']['arms']['hard']['path_kl'] = 0.02
        report['validation']['arms']['soft7']['path_kl'] = 0.04
        self.assertFalse(gate(report))


if __name__ == '__main__':
    unittest.main()
