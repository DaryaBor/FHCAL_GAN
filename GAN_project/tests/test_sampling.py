import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.sampling import balanced_split, plan_balanced_split, _quota


def fixture(momenta=(3, 4, 5), size=100):
    n = len(momenta) * size
    return dict(
        TargetModule=np.full(n, 8, dtype=np.int32),
        MomentumValue=np.repeat(momenta, size).astype(np.float32),
        ThetaValue=np.zeros(n, np.float32), PhiValue=np.zeros(n, np.float32),
        DX=np.zeros(n, np.float32), DY=np.zeros(n, np.float32),
        SourceTask=np.zeros(n, np.int32),
        OriginalEventIndex=np.tile(np.arange(size), len(momenta)),
        Split=np.zeros(n, np.int8),
    )


def identities(data, indices):
    return set(zip(data['MomentumValue'][indices], data['SourceTask'][indices],
                   data['OriginalEventIndex'][indices]))


class BalancedSamplingTests(unittest.TestCase):
    def test_minimum_and_exact_balance(self):
        data = fixture()
        result = balanced_split(data, min_train_events=100)
        self.assertEqual(result.train_counts, (34, 34, 34))
        self.assertEqual(result.val_counts, (4, 4, 4))
        self.assertEqual(len(result.train_indices), 102)
        self.assertFalse(set(result.train_indices) & set(result.val_indices))
        self.assertEqual(len(np.unique(result.train_indices)), 102)

    def test_reference_pairs_same_examples_even_if_reordered(self):
        all_data = fixture()
        holdout = fixture((3, 5))
        perm = np.random.default_rng(99).permutation(len(holdout['DX']))
        holdout = {k: v[perm] for k, v in holdout.items()}
        with tempfile.TemporaryDirectory() as tmp:
            all_path = Path(tmp) / 'M1_train_all.npz'
            no4_path = Path(tmp) / 'M1_train_no4.npz'
            np.savez(all_path, **all_data)
            np.savez(no4_path, **holdout)
            a = plan_balanced_split(all_path, min_train_events=100, seed=42)
            b = plan_balanced_split(no4_path, min_train_events=100, seed=42)
        self.assertEqual(len(a.train_indices), 150)
        self.assertEqual(len(b.train_indices), 100)
        self.assertEqual(a.reference_groups, 2)
        for ia, ib in [(a.train_indices, b.train_indices), (a.val_indices, b.val_indices)]:
            common = {event for event in identities(all_data, ia) if event[0] != 4}
            self.assertEqual(common, identities(holdout, ib))

    def test_m3_reference_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / 'M3_train_all.npz'
            b = Path(tmp) / 'M3_train_holdout.npz'
            np.savez(a, **fixture())
            np.savez(b, **fixture((3, 5)))
            self.assertEqual(plan_balanced_split(a, min_train_events=100).reference_groups, 2)

    def test_fixed_cap_and_minimum(self):
        data = fixture()
        result = balanced_split(data, min_train_events=100, events_per_group=40)
        self.assertEqual(result.train_counts, (36, 36, 36))
        self.assertEqual(result.val_counts, (4, 4, 4))
        with self.assertRaisesRegex(ValueError, 'minimum'):
            balanced_split(data, min_train_events=100, events_per_group=20)

    def test_seed_and_nested_selections(self):
        data = fixture()
        a = balanced_split(data, min_train_events=0, events_per_group=40)
        b = balanced_split(data, min_train_events=0, events_per_group=60)
        c = balanced_split(data, min_train_events=0, events_per_group=40, seed=99)
        self.assertTrue(set(a.train_indices) <= set(b.train_indices))
        self.assertTrue(set(a.val_indices) <= set(b.val_indices))
        self.assertFalse(set(a.train_indices) & set(b.val_indices))
        self.assertFalse(np.array_equal(a.train_indices, c.train_indices))

    def test_full_dataset_has_no_overlap(self):
        data = fixture()
        full = balanced_split(data, min_train_events=0)
        self.assertEqual(len(full.train_indices), 270)
        self.assertEqual(len(full.val_indices), 30)
        self.assertEqual(len(set(full.train_indices) | set(full.val_indices)), 300)

    def test_reject_short_group_or_test_events(self):
        data = fixture(size=10)
        with self.assertRaisesRegex(ValueError, 'available'):
            balanced_split(data, min_train_events=100)
        data = fixture()
        data['Split'][0] = 1
        with self.assertRaisesRegex(ValueError, 'external test'):
            balanced_split(data, min_train_events=100)

    def test_actual_target_arithmetic(self):
        train, val = _quota(700_000, None, 12, .1)
        self.assertEqual((train, val), (58_334, 6_482))
        self.assertGreaterEqual(train * 12, 700_000)
        self.assertEqual(train * 15, 875_010)
        self.assertGreaterEqual(_quota(700_000, None, 18, .1)[0] * 18, 700_000)

    def test_duplicate_identity_rejected(self):
        data = fixture()
        data['OriginalEventIndex'][1] = data['OriginalEventIndex'][0]
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            balanced_split(data, min_train_events=100)

    def test_reference_mismatched_source_events_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / 'M1_train_all.npz'
            b = Path(tmp) / 'M1_train_no4.npz'
            np.savez(a, **fixture())
            other = fixture((3, 5))
            other['OriginalEventIndex'][0] = 100
            np.savez(b, **other)
            with self.assertRaisesRegex(ValueError, 'Source events differ'):
                plan_balanced_split(a, min_train_events=100)

    def test_missing_reference_explained(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'M1_train_all.npz'
            np.savez(path, **fixture())
            with self.assertRaisesRegex(FileNotFoundError, 'Paired sampling'):
                plan_balanced_split(path, min_train_events=100)


if __name__ == '__main__':
    unittest.main()
