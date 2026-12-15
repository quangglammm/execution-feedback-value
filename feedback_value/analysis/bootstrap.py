"""Query-level bootstrap of a mean.

We resample whole queries with replacement. The values being resampled are the
out-of-fold per-query differences, so the interval reflects which queries we happened to
draw; it does not re-fit the policies (that would need nested CV inside every draw).
"""

from __future__ import annotations

import numpy as np


def bootstrap_mean(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Point estimate, one-sided 95% lower bound and two-sided 90% CI (percentile method).

    The one-sided 95% lower bound and the two-sided 90% interval's lower end are the
    same number (the 5th percentile), which is why the decision rule can use both.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[draws].mean(axis=1)
    lo, hi = np.percentile(means, [5, 95])
    return {
        "point": float(values.mean()),
        "lower95_one_sided": float(lo),
        "ci90": [float(lo), float(hi)],
        "se": float(means.std(ddof=1)),
        "n_queries": int(len(values)),
        "n_boot": int(n_boot),
    }
