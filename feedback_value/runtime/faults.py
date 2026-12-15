"""Positive control: a step-1 failure that is visible in z1 but invisible in the query.

For a chosen half of the control queries, step 1's tool call is NOT executed and the observation
is replaced by a recoverable error. Continuing alone should usually retry the call; a controller
that reads z1 can see the error and pick accordingly. If Δ_info cannot come out positive here,
the pipeline cannot be trusted to see a real signal.
"""

from __future__ import annotations

import random

FAULT_MESSAGE = "Error: the service timed out. Please retry the same call."


def pick_fault_queries(query_ids: list[str], n_queries: int, fraction: float, seed: int = 0) -> set[str]:
    """Of the first `n_queries` queries, a random `fraction` get the injected fault.

    The same ids come back for the same inputs, so a resumed run injects into the same queries.
    """
    control = list(query_ids[:n_queries])
    n_faulted = round(fraction * len(control))
    return set(random.Random(seed).sample(control, n_faulted))
