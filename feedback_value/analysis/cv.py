"""Grouped cross-validation and per-query averaging.

The unit of inference is the query. Several instances of one query (different step-1
seeds) must never be split between train and test, and must count once in a mean.
"""

from __future__ import annotations

import numpy as np


def assign_folds(query_ids: np.ndarray, n_folds: int, seed: int = 0) -> np.ndarray:
    """Fold number for every instance; all instances of a query share one fold."""
    unique = np.unique(query_ids)
    n_folds = max(2, min(n_folds, len(unique)))
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = {q: int(rank % n_folds) for q, rank in zip(unique[order], range(len(unique)), strict=True)}
    return np.array([fold_of[q] for q in query_ids])


def per_query_mean(values: np.ndarray, query_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average instance-level values within each query. Returns (sorted query ids, means)."""
    unique, inverse = np.unique(query_ids, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    return unique, sums / counts


def group_per_query(query_ids: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """The group of each query, in the (sorted) order of `per_query_mean`."""
    _, first = np.unique(query_ids, return_index=True)
    return groups[first]
