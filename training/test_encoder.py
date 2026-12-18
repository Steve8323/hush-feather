"""Standard-library checks. No tensor processing or accelerator required."""
from copy import deepcopy
import unittest

from training.encoder import ARMS, BATCH, RANK, SCREEN, SEEDS, plan, validate


class EncoderTests(unittest.TestCase):
    def test_schedule(self):
        lengths = [(i * 127) % 190 + 1 for i in range(69)]
        result = plan(lengths, 11, SCREEN)
        self.assertEqual(len(result), 500)
        self.assertEqual(result, plan(lengths, 11, SCREEN))
        self.assertNotEqual(result, plan(lengths, 23, SCREEN))
        self.assertEqual(sorted(i for batch in result[:9] for i in batch), list(range(69)))
        for batch in result:
            self.assertTrue(1 <= len(batch) <= BATCH)
            self.assertEqual(batch, sorted(batch, key=lengths.__getitem__))
        for steps in [1, 501, 2000]:
            self.assertRaises(ValueError, plan, lengths, 11, steps)

    def test_adapter_dimensions(self):
        self.assertEqual(RANK * (3072 + 768), 307200)
        self.assertEqual(SEEDS, (11, 23, 47))
        self.assertEqual(ARMS, ('ff', 'twin', 'lora'))

    def test_splits(self):
        row = dict(id='one', people=['a','b'], session='first', frames=25, tokens=[4, 5, 6])
        other = dict(id='two', people=['c','d'], session='second', frames=39, tokens=[999])
        seen, owners = set(), {}
        validate([row], 'train', seen, owners)
        validate([other], 'dev', seen, owners)
        for change in ({'id': 'two'}, {'people': ['a', 'b']}, {'session': 'second'},
                       {'tokens': [2, 6, 2]}, {'tokens': [True]}, {'frames': 0}):
            sample = dict(row, id='third', people=['e','f'], session='third') | change
            split = 'dev' if 'people' in change else 'train'
            self.assertRaises(ValueError, validate, [sample], split, deepcopy(seen), deepcopy(owners))


if __name__ == '__main__':
    unittest.main()
