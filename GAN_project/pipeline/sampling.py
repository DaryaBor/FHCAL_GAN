"""Reproducible, balanced event selection for FHCal M0--M3 training."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import numpy as np


GROUP_FIELDS = ('TargetModule', 'MomentumValue', 'ThetaValue', 'PhiValue', 'DX', 'DY')
DEFAULT_MIN_TRAIN_EVENTS = 700_000
DEFAULT_SAMPLE_SEED = 42
# For comparable samples in the all/holdout experiments, derive the quota
# from the smaller dataset even when training on the larger one.
PAIRED_REFERENCE = {
    'M1_train_all.npz': 'M1_train_no4.npz',
    'M3_train_all.npz': 'M3_train_holdout.npz',
}


@dataclass(frozen=True)
class BalancedSplit:
    train_indices: np.ndarray
    val_indices: np.ndarray
    groups: np.ndarray
    train_counts: tuple
    val_counts: tuple
    reference_groups: int
    seed: int


def _groups(data):
    missing = [k for k in GROUP_FIELDS if k not in data]
    if missing:
        raise ValueError(f'Balanced sampling requires NPZ fields {missing}')
    columns = [np.asarray(data[k], dtype=np.float64).reshape(-1) for k in GROUP_FIELDS]
    if len({len(a) for a in columns}) != 1 or not len(columns[0]):
        raise ValueError('Group metadata must have one value per event and be nonempty')
    keys = np.column_stack(columns)
    if not np.isfinite(keys).all() or np.any(keys[:, 0] != np.floor(keys[:, 0])):
        raise ValueError('Invalid physical group metadata')
    # Treat -0.0 and +0.0 as the same group, including in the seed hash.
    keys[keys == 0] = 0
    groups, inverse = np.unique(keys, axis=0, return_inverse=True)
    return groups, inverse.reshape(-1)


def _identity(data, n):
    required = ('SourceTask', 'OriginalEventIndex')
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f'Reproducible paired sampling requires NPZ fields {missing}')
    arrays = [np.asarray(data[k]).reshape(-1) for k in required]
    if any(a.shape != (n,) or not np.issubdtype(a.dtype, np.integer) for a in arrays):
        raise ValueError('SourceTask/OriginalEventIndex must be integer event arrays')
    if 'Split' in data:
        split = np.asarray(data['Split']).reshape(-1)
        if split.shape != (n,) or np.any(split != 0):
            raise ValueError('Use a training NPZ (Split=0), not an external test dataset')
    return arrays


def _group_rng(seed, key):
    # Independent of the number/order of other groups and Python's hash salt.
    payload = str(seed).encode('ascii') + b':' + np.asarray(key, dtype='<f8').tobytes()
    digest = hashlib.blake2b(payload, digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(digest, 'little'))


def _quota(min_train_events, events_per_group, n_reference, val_ratio):
    if events_per_group is not None:
        if events_per_group < 2:
            raise ValueError('FHCAL_EVENTS_PER_GROUP must be at least 2')
        val = max(1, int(events_per_group * val_ratio))
        return events_per_group - val, val
    if min_train_events == 0:
        return None, None  # full training dataset
    train = math.ceil(min_train_events / n_reference)
    val = max(1, math.ceil(train * val_ratio / (1 - val_ratio)))
    return train, val


def balanced_split(data, *, min_train_events=DEFAULT_MIN_TRAIN_EVENTS,
                   events_per_group=None, seed=DEFAULT_SAMPLE_SEED, val_ratio=.1,
                   reference_groups=None):
    """Split each exact physical group, without replacement or test leakage.

    min_train_events is the minimum AFTER validation. With a fixed cap,
    events_per_group counts train and validation together. Both full and
    capped selections reserve the same deterministic validation pool before
    subsampling, so selections stay nested when the quota changes.
    """
    if min_train_events < 0 or seed < 0 or not 0 < val_ratio < 1:
        raise ValueError('Invalid minimum train count, seed or validation ratio')
    groups, inverse = _groups(data)
    task, original = _identity(data, len(inverse))
    n_reference = len(groups) if reference_groups is None else int(reference_groups)
    if not 1 <= n_reference <= len(groups):
        raise ValueError('Invalid reference group count')
    train_quota, val_quota = _quota(min_train_events, events_per_group, n_reference, val_ratio)
    if train_quota is not None and train_quota * len(groups) < min_train_events:
        raise ValueError(
            f'Requested quota gives only {train_quota * len(groups):,} training events; '
            f'minimum is {min_train_events:,}. Increase FHCAL_EVENTS_PER_GROUP.'
        )

    # Group rows in one pass rather than scanning the full input for each group.
    group_order = np.argsort(inverse, kind='stable')
    boundaries = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(groups)))]
    train_parts, val_parts = [], []
    for i, key in enumerate(groups):
        rows = group_order[boundaries[i]:boundaries[i+1]]
        # Stable physical event identity allows the same shared group to be
        # sampled identically even if its rows appear in a different order.
        rows = rows[np.lexsort((original[rows], task[rows]))]
        if len(rows) < 2:
            raise ValueError(f'Group {tuple(key)} has fewer than two events')
        if np.any((task[rows[1:]] == task[rows[:-1]]) &
                  (original[rows[1:]] == original[rows[:-1]])):
            raise ValueError(f'Duplicate source event identity in group {tuple(key)}')
        rows = _group_rng(seed, key).permutation(rows)
        full_val = min(len(rows)-1, max(1, math.ceil(len(rows)*val_ratio)))
        val_pool, train_pool = rows[:full_val], rows[full_val:]
        n_train = len(train_pool) if train_quota is None else train_quota
        n_val = len(val_pool) if val_quota is None else val_quota
        if n_train > len(train_pool) or n_val > len(val_pool):
            raise ValueError(
                f'Group {tuple(key)}: requested train/val {n_train:,}/{n_val:,}, '
                f'available {len(train_pool):,}/{len(val_pool):,}. '
                'Reduce the quota or provide more events; no oversampling is used.'
            )
        train_parts.append(train_pool[:n_train])
        val_parts.append(val_pool[:n_val])

    train = np.concatenate(train_parts)
    val = np.concatenate(val_parts)
    if len(train) < min_train_events:
        raise ValueError(f'Only {len(train):,} training events; minimum is {min_train_events:,}')
    return BalancedSplit(train, val, groups, tuple(map(len, train_parts)),
                         tuple(map(len, val_parts)), n_reference, seed)


def plan_balanced_split(path, *, min_train_events=DEFAULT_MIN_TRAIN_EVENTS,
                        events_per_group=None, seed=DEFAULT_SAMPLE_SEED, val_ratio=.1):
    """Read only NPZ metadata when planning; skip loading the energy maps."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        reference_count = None
        reference_name = PAIRED_REFERENCE.get(path.name)
        if reference_name and events_per_group is None and min_train_events > 0:
            reference_path = path.with_name(reference_name)
            if not reference_path.is_file():
                raise FileNotFoundError(
                    f'Paired sampling requires {reference_path}; keep both training '
                    'files together or set an identical FHCAL_EVENTS_PER_GROUP for both runs.'
                )
            groups, inverse = _groups(data)
            task, original = _identity(data, len(inverse))
            with np.load(reference_path, allow_pickle=False) as ref:
                ref_groups, ref_inverse = _groups(ref)
                ref_task, ref_original = _identity(ref, len(ref_inverse))
            group_lookup = {tuple(key): i for i, key in enumerate(groups)}
            if not set(map(tuple, ref_groups)).issubset(group_lookup):
                raise ValueError(f'{reference_path} contains groups absent from {path}')
            # A common group must contain the same underlying source events,
            # otherwise equal seeds/quotas cannot ensure a fair paired comparison.
            order = np.lexsort((original, task, inverse))
            ref_order = np.lexsort((ref_original, ref_task, ref_inverse))
            ends = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(groups)))]
            ref_ends = np.r_[0, np.cumsum(np.bincount(ref_inverse, minlength=len(ref_groups)))]
            for j, key in enumerate(ref_groups):
                i = group_lookup[tuple(key)]
                a = order[ends[i]:ends[i+1]]
                b = ref_order[ref_ends[j]:ref_ends[j+1]]
                if (not np.array_equal(task[a], ref_task[b]) or
                        not np.array_equal(original[a], ref_original[b])):
                    raise ValueError(f'Source events differ in shared group {tuple(key)} '
                                     f'between {path.name} and {reference_path.name}')
            reference_count = len(ref_groups)
        return balanced_split(data, min_train_events=min_train_events,
                              events_per_group=events_per_group, seed=seed,
                              val_ratio=val_ratio, reference_groups=reference_count)
