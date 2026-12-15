"""Step 3 and 4 of the analysis: policies and the matched token budget.

A policy looks at features x and picks one candidate k by

    argmax_k  p(x, k) - lam * c(x, k) / c_scale

where p is the predicted success probability, c the predicted token cost, and c_scale
the mean cost in the training data so that lam has no units. lam = 0 is the unconstrained
router; a larger lam pushes it towards cheaper candidates.

Models (one per candidate):
  p  logistic regression or HistGradientBoosting, trained on seed-level outcomes.
     We do not repeat rows once per seed. A cell with mean accuracy a over s seeds becomes
     two weighted rows (label 1, weight s*a) and (label 0, weight s*(1-a)), which is the
     same likelihood with a smaller matrix.
  c  ridge regression on the same features. A per-candidate training mean would be simpler,
     but cost depends on step 1 (an error means a longer run), and that dependence is
     exactly what a closed-loop policy should be allowed to use. The ridge also gets the
     query-only router a fair shot at predicting cost from the query.

Everything that is tuned (lam, learned-vs-fallback, the budget B*) is tuned on *inner*
out-of-fold predictions inside the training fold, never on the rows it is applied to.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge

from feedback_value.analysis.cv import assign_folds
from feedback_value.analysis.outcomes import Outcomes

LEARNERS = ("logistic", "gbdt")


def make_classifier(learner: str, seed: int = 0):
    if learner == "logistic":
        return LogisticRegression(max_iter=1000)
    if learner == "gbdt":
        return HistGradientBoostingClassifier(
            max_depth=3, max_iter=100, learning_rate=0.1, min_samples_leaf=20, random_state=seed
        )
    raise ValueError(f"unknown learner {learner!r}; use one of {LEARNERS}")


# ---------------------------------------------------------------- per-candidate models


class CandidateModels:
    """Success and cost predictors, one pair per candidate."""

    def __init__(self, learner: str = "logistic", seed: int = 0, ridge_alpha: float = 1.0):
        self.learner, self.seed, self.ridge_alpha = learner, seed, ridge_alpha

    def fit(self, x: np.ndarray, acc: np.ndarray, cost: np.ndarray, n_seeds: np.ndarray) -> CandidateModels:
        self.success, self.spend = [], []
        self.cost_scale = float(cost.mean())
        for k in range(acc.shape[1]):
            self.success.append(self._fit_success(x, acc[:, k], n_seeds[:, k]))
            ridge = Ridge(alpha=self.ridge_alpha)
            ridge.fit(x, cost[:, k] / self.cost_scale, sample_weight=n_seeds[:, k])
            self.spend.append(ridge)
        return self

    def _fit_success(self, x: np.ndarray, acc: np.ndarray, n_seeds: np.ndarray):
        w_correct, w_wrong = n_seeds * acc, n_seeds * (1 - acc)
        if w_correct.sum() <= 0 or w_wrong.sum() <= 0:  # one class only: predict its rate
            return float(w_correct.sum() / (w_correct.sum() + w_wrong.sum()))
        rows = np.vstack([x, x])
        labels = np.r_[np.ones(len(x)), np.zeros(len(x))]
        weights = np.r_[w_correct, w_wrong]
        keep = weights > 0
        model = make_classifier(self.learner, self.seed)
        return model.fit(rows[keep], labels[keep], sample_weight=weights[keep])

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(success probability, token cost), each shaped (n, K)."""
        p = np.column_stack(
            [np.full(len(x), m) if isinstance(m, float) else m.predict_proba(x)[:, 1] for m in self.success]
        )
        c = np.column_stack([np.maximum(r.predict(x) * self.cost_scale, 0.0) for r in self.spend])
        return p, c


def fit_models(outcomes: Outcomes, x: np.ndarray, rows: np.ndarray, learner: str, seed: int):
    return CandidateModels(learner, seed).fit(
        x[rows], outcomes.acc[rows], outcomes.cost[rows], outcomes.n_seeds[rows]
    )


def out_of_fold_predict(outcomes, x, rows, folds, learner, seed) -> tuple[np.ndarray, np.ndarray]:
    """Predictions for `rows` from models that never saw the row's own query."""
    p = np.zeros((len(rows), len(outcomes.candidates)))
    c = np.zeros_like(p)
    for f in np.unique(folds):
        held_out = folds == f
        models = fit_models(outcomes, x, rows[~held_out], learner, seed)
        p[held_out], c[held_out] = models.predict(x[rows[held_out]])
    return p, c


# ---------------------------------------------------------------- choosing


def choose(p: np.ndarray, c: np.ndarray, lam: float, c_scale: float) -> np.ndarray:
    return np.argmax(p - lam * c / c_scale, axis=1)


def realized(table: np.ndarray, choice: np.ndarray) -> np.ndarray:
    """table[i, choice[i]] for every i."""
    return table[np.arange(len(choice)), choice]


def tune_lambda(p, c, true_cost, c_scale, budget, tol: float = 0.01, max_steps: int = 40) -> float:
    """Find the smallest-effort lam whose mean realized spend is close to `budget`.

    Mean spend falls (roughly) as lam grows, so we bisect. If lam = 0 already spends no
    more than the budget we keep 0: a policy is never pushed to spend *more*, and the
    one-way rule handles the case where it spends less. Spend is a step function of lam,
    so we return the lam that came closest rather than insisting on exact equality.
    """

    def spend(lam):
        return realized(true_cost, choose(p, c, lam, c_scale)).mean()

    if spend(0.0) <= budget:
        return 0.0
    lo, hi = 0.0, 1.0
    while spend(hi) > budget and hi < 1e4:
        lo, hi = hi, hi * 2
    best, best_gap = hi, abs(spend(hi) - budget)
    for _ in range(max_steps):
        mid = (lo + hi) / 2
        s = spend(mid)
        if abs(s - budget) < best_gap:
            best, best_gap = mid, abs(s - budget)
        if best_gap <= tol * budget:
            break
        lo, hi = (mid, hi) if s > budget else (lo, mid)
    return best


def best_fixed_choice(acc: np.ndarray, cost: np.ndarray, budget: float) -> int:
    """The most accurate candidate whose mean cost fits the budget (else the cheapest).

    Keeping the fallback inside the budget stops it from winning just by spending more.
    """
    mean_cost = cost.mean(axis=0)
    affordable = np.flatnonzero(mean_cost <= budget)
    if len(affordable) == 0:
        return int(np.argmin(mean_cost))
    return int(affordable[np.argmax(acc.mean(axis=0)[affordable])])


# ---------------------------------------------------------------- one fitted router


@dataclass
class Router:
    """A fitted policy: learned models + tuned lam, or a single fixed candidate."""

    models: CandidateModels
    lam: float
    fixed_arm: int  # the fallback candidate
    use_fallback: bool
    inner_acc_learned: float = float("nan")
    inner_acc_fallback: float = float("nan")
    budget: float = float("nan")
    notes: dict = field(default_factory=dict)

    def choose(self, x: np.ndarray) -> np.ndarray:
        if self.use_fallback:
            return np.full(len(x), self.fixed_arm)
        p, c = self.models.predict(x)
        return choose(p, c, self.lam, self.models.cost_scale)


def inner_folds(outcomes, rows, n_inner, seed):
    return assign_folds(outcomes.query_ids[rows], n_inner, seed)


def unconstrained_spend(outcomes, x, rows, learner, n_inner=3, seed=0) -> float:
    """B*: mean tokens of the lam = 0 router, from inner out-of-fold predictions.

    Run this with the query-only features; every policy in the fold is then tuned to it.
    """
    folds = inner_folds(outcomes, rows, n_inner, seed)
    p, c = out_of_fold_predict(outcomes, x, rows, folds, learner, seed)
    scale = outcomes.cost[rows].mean()
    return float(realized(outcomes.cost[rows], choose(p, c, 0.0, scale)).mean())


def fallback_accuracy(outcomes, rows, folds, budget) -> float:
    """Inner out-of-fold accuracy of 'always the best fixed arm', picked without the held-out fold."""
    hits = np.zeros(len(rows))
    for f in np.unique(folds):
        held_out = folds == f
        train = rows[~held_out]
        arm = best_fixed_choice(outcomes.acc[train], outcomes.cost[train], budget)
        hits[held_out] = outcomes.acc[rows[held_out], arm]
    return float(hits.mean())


def fit_router(outcomes, x, rows, budget, learner="logistic", n_inner=3, seed=0) -> Router:
    """Fit one policy on the training rows and tune it to spend `budget`.

    1. out-of-fold predictions on the training rows (inner CV);
    2. bisect lam on those predictions until mean spend is about `budget`;
    3. keep the learned router only if its inner accuracy beats the best fixed arm's.
       The same rule applies to every policy, so a weak router cannot lose to a
       trivial baseline by overfitting.
    """
    folds = inner_folds(outcomes, rows, n_inner, seed)
    p, c = out_of_fold_predict(outcomes, x, rows, folds, learner, seed)
    scale = float(outcomes.cost[rows].mean())
    lam = tune_lambda(p, c, outcomes.cost[rows], scale, budget)
    learned = realized(outcomes.acc[rows], choose(p, c, lam, scale)).mean()
    fallback = fallback_accuracy(outcomes, rows, folds, budget)
    return Router(
        models=fit_models(outcomes, x, rows, learner, seed),
        lam=lam,
        fixed_arm=best_fixed_choice(outcomes.acc[rows], outcomes.cost[rows], budget),
        use_fallback=bool(learned <= fallback),
        inner_acc_learned=float(learned),
        inner_acc_fallback=fallback,
        budget=float(budget),
    )
