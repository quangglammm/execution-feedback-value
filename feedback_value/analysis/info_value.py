"""Step 5 of the analysis: score policies out of fold and measure information value.

    Delta_info = mean over queries of  acc[q, pi_CL's choice] - acc[q, pi_OL's choice]

Both policies choose among the same branched continuations; the only difference is that
pi_CL also sees step 1. Both get the same token allowance B* (the unconstrained query-only
router's spend), and a gain only counts if pi_CL really stayed within it.

Why the allowance and not pi_OL's own spend: pi_OL may spend up to B* too, but often finds that a
cheap fixed arm is its best use of it. When that arm is `alone`, the cheapest one, any escalation
costs more, so "pi_OL must spend at least as much" would reject every possible gain. pi_OL turning
tokens down is not pi_CL buying its gain. What pi_CL spent beyond pi_OL is always reported.

Every number here comes from out-of-fold choices: the policy that picks for query q was
trained on queries in other folds only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.analysis.cv import assign_folds, group_per_query, per_query_mean
from feedback_value.analysis.outcomes import Outcomes
from feedback_value.analysis.policies import fit_router, realized, unconstrained_spend


@dataclass
class Settings:
    learner: str = "logistic"
    n_folds: int = 5
    n_inner: int = 3
    n_boot: int = 2000
    seed: int = 0
    # pi_CL is tuned to (1 - headroom) * B*. Spend on new queries misses its target by a percent or two
    # either way, so tuning to B* exactly would break the spend rule half of the time.
    headroom: float = 0.03


@dataclass
class RouterRun:
    """Out-of-fold behaviour of one policy."""

    choice: np.ndarray  # (n,) candidate index chosen for every instance
    lam: list[float]  # per outer fold
    used_fallback: list[bool]  # per outer fold


def fold_budgets(outcomes: Outcomes, x_query: np.ndarray, folds: np.ndarray, s: Settings) -> dict[int, float]:
    """B* for each outer fold, from the query-only router on that fold's training rows."""
    return {
        int(f): unconstrained_spend(
            outcomes, x_query, np.flatnonzero(folds != f), s.learner, s.n_inner, s.seed
        )
        for f in np.unique(folds)
    }


def run_router(outcomes: Outcomes, x: np.ndarray, folds: np.ndarray, budgets: dict[int, float], s: Settings):
    """Out-of-fold choices of one policy, each fold tuned to that fold's budget."""
    choice = np.zeros(len(outcomes), dtype=int)
    lams, fallbacks = [], []
    for f in np.unique(folds):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        router = fit_router(outcomes, x, train, budgets[int(f)], s.learner, s.n_inner, s.seed)
        choice[test] = router.choose(x[test])
        lams.append(router.lam)
        fallbacks.append(router.use_fallback)
    return RouterRun(choice, lams, fallbacks)


def realized_per_query(outcomes: Outcomes, choice: np.ndarray):
    """(query ids, accuracy, cost) of a policy's choices, one value per query."""
    ids, acc = per_query_mean(realized(outcomes.acc, choice), outcomes.query_ids)
    _, cost = per_query_mean(realized(outcomes.cost, choice), outcomes.query_ids)
    return ids, acc, cost


@dataclass
class InfoValue:
    folds: np.ndarray
    budgets: dict[int, float]
    open_loop: RouterRun
    closed_loop: RouterRun
    query_ids: np.ndarray
    acc_ol: np.ndarray
    acc_cl: np.ndarray
    cost_ol: np.ndarray
    cost_cl: np.ndarray
    allowance: np.ndarray  # per query: B* of the fold it was tested in
    delta: dict  # bootstrap summary of acc_cl - acc_ol

    @property
    def spend_ok(self) -> bool:
        """True if pi_CL stayed within the allowance both policies had, so a gain is not bought."""
        return bool(self.cost_cl.mean() <= self.allowance.mean())

    @property
    def extra_spend(self) -> float:
        """How much more pi_CL spent than pi_OL really did, as a share of pi_OL's spend (reported only)."""
        return float(self.cost_cl.mean() / self.cost_ol.mean() - 1)


def measure_info_value(
    outcomes: Outcomes,
    open_loop_features: Callable,
    closed_loop_features: Callable,
    s: Settings | None = None,
) -> InfoValue:
    """Delta_info for one benchmark, from 5-fold CV grouped by query."""
    s = s or Settings()
    x_ol = open_loop_features(outcomes.step1)
    x_cl = closed_loop_features(outcomes.step1)
    folds = assign_folds(outcomes.query_ids, s.n_folds, s.seed)
    budgets = fold_budgets(outcomes, x_ol, folds, s)
    ol = run_router(outcomes, x_ol, folds, budgets, s)
    cl_budgets = {f: (1 - s.headroom) * b for f, b in budgets.items()}
    cl = run_router(outcomes, x_cl, folds, cl_budgets, s)

    ids, acc_ol, cost_ol = realized_per_query(outcomes, ol.choice)
    _, acc_cl, cost_cl = realized_per_query(outcomes, cl.choice)
    _, allowance = per_query_mean(np.array([budgets[int(f)] for f in folds]), outcomes.query_ids)
    groups = group_per_query(outcomes.query_ids, outcomes.groups)
    delta = bootstrap_mean(acc_cl - acc_ol, s.n_boot, s.seed, groups)
    return InfoValue(folds, budgets, ol, cl, ids, acc_ol, acc_cl, cost_ol, cost_cl, allowance, delta)


def measure_closed_loop_gap(
    result: InfoValue,
    branch: Outcomes,
    native: Outcomes,
    open_loop_features: Callable,
    s: Settings | None = None,
) -> dict:
    """Delta_CL: pi_CL on the branch arm against a query-only router fit on the native arm.

    The native router sees the same folds (by query) and is tuned to the same per-fold B*.
    It differs from pi_OL in that its candidates ran from scratch, so unlike the branch
    arm it is free of any lock-in to a shared first step.
    """
    s = s or Settings()
    fold_of_query = dict(zip(branch.query_ids, result.folds, strict=True))
    native = native.take(np.array([q in fold_of_query for q in native.query_ids]))
    if len(native) == 0:
        return {"skipped": "native records share no queries with the branch arm"}
    folds = np.array([fold_of_query[q] for q in native.query_ids])
    run = run_router(native, open_loop_features(native.step1), folds, result.budgets, s)
    ids, acc_native, cost_native = realized_per_query(native, run.choice)

    both, in_cl, in_native = np.intersect1d(result.query_ids, ids, return_indices=True)
    diff = result.acc_cl[in_cl] - acc_native[in_native]
    groups = group_per_query(branch.query_ids, branch.groups)[in_cl]
    return {
        **bootstrap_mean(diff, s.n_boot, s.seed, groups),
        "acc_native_router": float(acc_native[in_native].mean()),
        "spend_native_router": float(cost_native[in_native].mean()),
        "spend_cl": float(result.cost_cl[in_cl].mean()),
        "spend_ok": bool(result.cost_cl[in_cl].mean() <= result.allowance[in_cl].mean()),
        "n_queries": int(len(both)),
    }
