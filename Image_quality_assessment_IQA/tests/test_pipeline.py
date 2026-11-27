# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import unittest
from pathlib import Path

import iqa_predictor
import screen_dataset


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / 'data' / 'MyScreenDataset'


class SplitIntegrityTest(unittest.TestCase):
    def test_source_disjoint(self):
        seen = {}
        for split in ('train', 'val', 'test'):
            payload = json.loads((ROOT / 'data' / 'splits' / f'{split}.json').read_text(encoding='utf-8'))
            for record in payload['sources']:
                self.assertNotIn(record['source_id'], seen)
                seen[record['source_id']] = split
        self.assertEqual(len(seen), 199)

    def test_dataset_does_not_leak_test_into_stage1(self):
        train_ds = screen_dataset.ScreenSimCLR2Dataset(str(DATA_ROOT), 'train')
        test_ds = screen_dataset.ScreenSimCLR2Dataset(str(DATA_ROOT), 'test')
        train_paths = set(train_ds.all_paths)
        test_paths = set(test_ds.all_paths)
        self.assertFalse(train_paths & test_paths)
        self.assertEqual(len(test_paths), 30 * 35)


class HashUtilityTest(unittest.TestCase):
    def test_hex_and_hamming(self):
        bits = [1, 0] * 32
        hash_hex = iqa_predictor.bits_to_hex(bits)
        self.assertEqual(len(hash_hex), 16)
        self.assertEqual(iqa_predictor.hamming_distance(hash_hex, hash_hex), 0)
        changed = iqa_predictor.bits_to_hex([0] * 64)
        self.assertEqual(iqa_predictor.hamming_distance(hash_hex, changed), 32)


if __name__ == '__main__':
    unittest.main()
