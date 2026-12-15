"""Deterministic stratified, grouped, and time-series splitters."""

from __future__ import annotations

import random
from collections import defaultdict


def _shuffled(indices, rng):
    result = list(indices)
    rng.shuffle(result)
    return result


def stratified_split(labels, test_ratio=0.25, seed=42):
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be in (0, 1)")
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for i, label in enumerate(labels or []):
        by_label[str(label)].append(i)
    train, test = [], []
    for label in sorted(by_label):
        idx = _shuffled(by_label[label], rng)
        n_test = int(round(len(idx) * test_ratio))
        n_test = min(max(n_test, 1), len(idx) - 1) if len(idx) > 1 else 0
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    return {"train": sorted(train), "test": sorted(test)}


def stratified_kfold(labels, n_splits=5, seed=42):
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for i, label in enumerate(labels or []):
        by_label[str(label)].append(i)
    folds = [[] for _ in range(n_splits)]
    for label in sorted(by_label):
        idx = _shuffled(by_label[label], rng)
        for j, sample in enumerate(idx):
            folds[j % n_splits].append(sample)
    all_indices = set(range(len(labels or [])))
    return [{"train": sorted(all_indices - set(test)), "test": sorted(test)} for test in folds]


def group_kfold(groups, n_splits=5, seed=42):
    unique = sorted({str(g) for g in groups or []})
    rng = random.Random(seed)
    rng.shuffle(unique)
    fold_of_group = {g: i % n_splits for i, g in enumerate(unique)}
    folds = [[] for _ in range(n_splits)]
    for i, group in enumerate(groups or []):
        folds[fold_of_group[str(group)]].append(i)
    all_indices = set(range(len(groups or [])))
    return [{"train": sorted(all_indices - set(test)), "test": sorted(test)} for test in folds]


def time_series_folds(n_samples, n_splits=3, initial_train=10, gap=0):
    if n_splits < 1 or initial_train < 1:
        raise ValueError("n_splits and initial_train must be positive")
    if n_samples <= initial_train:
        raise ValueError("n_samples must exceed initial_train")
    fold_size = (n_samples - initial_train) // n_splits
    if fold_size < 1:
        raise ValueError("not enough samples for the requested splits")
    folds = []
    for k in range(n_splits):
        train_end = initial_train + k * fold_size
        test_start = train_end + gap
        test_end = test_start + fold_size if k < n_splits - 1 else n_samples
        folds.append({"train": list(range(train_end)), "test": list(range(test_start, test_end))})
    return folds
