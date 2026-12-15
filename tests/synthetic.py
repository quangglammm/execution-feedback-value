"""Synthetic runs with a known answer, for testing the analysis offline.

Three candidates with equal cost. In the informative world the right candidate depends
on a step-1 flag (tool_error) that the query text cannot reveal: after an error
"verifier" is right, otherwise "alone" is. In the uninformative world the query's keyword
(urgent or routine) decides instead, so a query-only router can already be right and step 1 adds nothing.
"""

from __future__ import annotations

import numpy as np

from feedback_value.records import EpisodeRecord, Step1Record, Tokens

WORDS = "alpha beta gamma delta kappa sigma omega lambda theta zeta rho tau".split()
CANDIDATES = ("alone", "sc", "verifier")


def make_runs(
    n_queries: int = 120,
    informative: bool = True,
    n_seeds: int = 4,
    seed: int = 0,
    costs: dict[str, int] | None = None,
    benchmark: str = "synthetic",
    fault_injected: bool = False,
    native: bool = False,
):
    """Return (step1 records, episode records)."""
    rng = np.random.default_rng(seed)
    costs = costs or {"alone": 1000, "sc": 1000, "verifier": 1000}
    step1, episodes = [], []
    for q in range(n_queries):
        qid = f"q{q}"
        error = bool(rng.random() < 0.5)
        urgent = bool(rng.random() < 0.5)
        query = " ".join([*rng.choice(WORDS, size=6), "urgent" if urgent else "routine"])
        step1.append(
            Step1Record(
                benchmark=benchmark,
                query_id=qid,
                query=query,
                step1_seed=0,
                thought="look it up",
                tool_name="search",
                tool_args="{}",
                observation="error: not found" if error else "ok: 3 rows",
                flags={"tool_error": error, "state_changed": False, "empty_result": False},
                tokens=Tokens(input=300, output=50),
                fault_injected=fault_injected and error,
            )
        )
        for arm in ("branch", "native") if native else ("branch",):
            for cand in CANDIDATES:
                p = success_rate(cand, error if informative else urgent)
                for r in range(n_seeds):
                    tokens = Tokens(input=costs[cand] - 100, output=100)
                    episodes.append(
                        EpisodeRecord(
                            benchmark=benchmark,
                            query_id=qid,
                            arm=arm,
                            candidate=cand,
                            seed=r,
                            step1_seed=0 if arm == "branch" else None,
                            correct=bool(rng.random() < p),
                            tokens=tokens,
                            fault_injected=fault_injected and error,
                        )
                    )
    return step1, episodes


def success_rate(candidate: str, deciding_bit: bool) -> float:
    right = "verifier" if deciding_bit else "alone"
    return 0.9 if candidate == right else 0.2
