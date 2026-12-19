"""Bootstrap of a per-query mean, resampling groups of related queries.

Queries are not always independent: WorkBench's 690 tasks are 69 templates with 10 fillings each, and
MuSiQue questions reuse each other's single-hop facts. If step 1 helps on one filling it tends to help
on the others, so resampling single queries would make the interval too narrow. We therefore resample
whole groups with replacement. Without `groups`, every query is its own group (the plain bootstrap).

The values being resampled are the out-of-fold per-query differences, so the interval reflects which
groups we happened to draw; it does not re-fit the policies (that would need nested CV inside every draw).
"""

from __future__ import annotations

import numpy as np


def bootstrap_mean(
    values: np.ndarray, n_boot: int = 2000, seed: int = 0, groups: np.ndarray | None = None
) -> dict:
    """Point estimate, one-sided 95% lower bound and two-sided 90% CI (percentile method).

    The mean is over queries, so a group counts in proportion to its size. The one-sided 95%
    lower bound and the two-sided 90% interval's lower end are the same number (the 5th
    percentile), which is why the decision rule can use both.
    """
    values = np.asarray(values, dtype=float)
    groups = np.arange(len(values)) if groups is None else np.asarray(groups)
    _, group_of = np.unique(groups, return_inverse=True)
    sums, sizes = np.bincount(group_of, weights=values), np.bincount(group_of)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    lo, hi = np.percentile(means, [5, 95])
    return {
        "point": float(values.mean()),
        "lower95_one_sided": float(lo),
        "ci90": [float(lo), float(hi)],
        "se": float(means.std(ddof=1)),
        "n_queries": int(len(values)),
        "n_groups": int(len(sums)),
        "n_boot": int(n_boot),
    }
