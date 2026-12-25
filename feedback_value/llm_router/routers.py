"""From the reading model's answers to two routers and the difference between them (docs/llm-router.md).

Both routers learn from the hashed words of the query and the model's eight scores. They differ only in
whether the model had seen step 1 when it gave those scores. Folds, learners, fallback and the allowance B*
are H1's own code.

Every query has one first step here, so rows of the outcome table are queries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.analysis.cv import assign_folds
from feedback_value.analysis.features import query_features
from feedback_value.analysis.info_value import RouterRun, Settings, fold_budgets, run_router, split_settings
from feedback_value.analysis.outcomes import Outcomes, build_outcomes
from feedback_value.analysis.policies import realized
from feedback_value.h1.analyze import load
from feedback_value.llm_router.records import ReadRecord
from feedback_value.records import CANDIDATES

NUMBERS = tuple(str(i) for i in range(1, len(CANDIDATES) + 1))
FLOOR = -10.0  # log-probabilities below this say the same: "surely not"


def load_outcomes(step1_path: str, episodes_path: str) -> Outcomes:
    """H1's outcome table, without step 1's token log-probabilities: they are large and not used here."""
    _, step1, episodes, _ = load([step1_path], [episodes_path])
    return build_outcomes([replace(r, token_logprobs=None) for r in step1], episodes, arm="branch")


# ------------------------------------------------------------------ scores


def option_logprobs(first_token: list[list]) -> tuple[np.ndarray, int]:
    """(log-probability of each option, renormalised over the eight; how many of the eight were returned).

    Spellings of a number (" 3", "3") are added up. A number that was not returned gets the lowest probability
    that was. If none was returned, all options are equal.
    """
    mass = dict.fromkeys(NUMBERS, 0.0)
    for token, logprob in first_token:
        if token.strip() in mass:
            mass[token.strip()] += math.exp(logprob)
    n_returned = sum(p > 0 for p in mass.values())
    if n_returned == 0:
        return np.full(len(NUMBERS), -math.log(len(NUMBERS))), 0
    lowest = min(math.exp(logprob) for _, logprob in first_token)
    logs = np.log([max(p or lowest, 1e-300) for p in mass.values()])
    return logs - np.logaddexp.reduce(logs), n_returned


@dataclass
class Reads:
    """What the model said about every query under one condition, in the order of the outcome table."""

    logprobs: np.ndarray  # (n, 8)
    tokens: np.ndarray  # (n,) what the call cost; the router pays it on top of the episode
    n_without_numbers: int = 0  # replies in which none of the eight numbers was among the likely tokens

    @property
    def scores(self) -> np.ndarray:
        """(n, 8) from -1 to 0, near the scale of the hashed words, as the learners do not standardise."""
        return np.maximum(self.logprobs, FLOOR) / -FLOOR


def to_reads(records: list[ReadRecord]) -> Reads:
    parsed = [option_logprobs(r.first_token) for r in records]
    return Reads(
        np.array([logs for logs, _ in parsed]),
        np.array([r.tokens.total for r in records], dtype=float),
        sum(n == 0 for _, n in parsed),
    )


# ------------------------------------------------------------------ routers


@dataclass
class Allowance:
    """H1's folds and B*, one entry per split. Set once on the real outcomes and used everywhere."""

    folds: list[np.ndarray]
    budgets: list[dict[int, float]]

    @property
    def mean(self) -> float:
        """B* averaged over queries and splits."""
        per_split = [
            np.mean([budgets[int(f)] for f in folds])
            for folds, budgets in zip(self.folds, self.budgets, strict=True)
        ]
        return float(np.mean(per_split))


def h1_allowance(outcomes: Outcomes, s: Settings) -> Allowance:
    if len(set(outcomes.query_ids)) != len(outcomes):
        raise ValueError("expected one first step per query")
    if outcomes.candidates != CANDIDATES:
        raise ValueError("the prompt offers all eight candidates, so the runs must have them too")
    x = query_features(outcomes.step1)
    folds = [assign_folds(outcomes.query_ids, split.n_folds, split.seed) for split in split_settings(s)]
    budgets = [fold_budgets(outcomes, x, f, split) for f, split in zip(folds, split_settings(s), strict=True)]
    return Allowance(folds, budgets)


@dataclass
class Routed:
    """One router's out-of-fold behaviour. Accuracy and spend are per query, averaged over the splits."""

    acc: np.ndarray
    cost: np.ndarray
    runs: list[RouterRun]

    def summary(self) -> dict:
        return {
            "acc": float(self.acc.mean()),
            "spend": float(self.cost.mean()),
            "fallback_share": float(np.mean([run.used_fallback for run in self.runs])),
            "picks": pick_shares(np.concatenate([run.choice for run in self.runs])),
        }


def pick_shares(choice: np.ndarray) -> dict[str, float]:
    return {name: float(np.mean(choice == k)) for k, name in enumerate(CANDIDATES)}


def route(
    outcomes: Outcomes, x: np.ndarray, tokens: np.ndarray | float, allowance: Allowance, s: Settings,
    headroom: float,
) -> Routed:  # fmt: skip
    """Train and score one router. `tokens` are charged for every query, whatever is picked."""
    charged = replace(outcomes, cost=outcomes.cost + np.broadcast_to(tokens, len(outcomes))[:, None])
    runs = []
    for folds, budgets, split in zip(allowance.folds, allowance.budgets, split_settings(s), strict=True):
        target = {f: (1 - headroom) * b for f, b in budgets.items()}
        runs.append(run_router(charged, x, folds, target, split))
    acc = np.mean([realized(charged.acc, run.choice) for run in runs], axis=0)
    cost = np.mean([realized(charged.cost, run.choice) for run in runs], axis=0)
    return Routed(acc, cost, runs)


def route_reads(
    outcomes: Outcomes, scores: np.ndarray, tokens: np.ndarray, allowance: Allowance, s: Settings
) -> Routed:
    """A router that learns from the query and the model's scores. Both conditions get the same headroom."""
    x = np.hstack([query_features(outcomes.step1), scores])
    return route(outcomes, x, tokens, allowance, s, s.headroom)


def compare(outcomes: Outcomes, left: np.ndarray, right: np.ndarray, s: Settings) -> dict:
    """Mean difference per query, with H1's bootstrap over groups."""
    return bootstrap_mean(left - right, s.n_boot, s.seed, outcomes.groups)


# ------------------------------------------------------------------ a step 1 that says nothing


def null_scores(without: np.ndarray, with_step1: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Scores as if step 1 had been another query's.

    A least squares fit says which part of the scores with step 1 the scores without it already give. Each
    query keeps that part and gets the remainder of a random other query. The remainders are uncorrelated with
    the fit, so the result varies as much as the real scores do. Adding another query's *change* would not: a
    score that is already high can mostly fall, and breaking that link doubles the variance.
    """
    x = np.hstack([np.ones((len(without), 1)), without])
    fitted = x @ np.linalg.lstsq(x, with_step1, rcond=None)[0]
    return fitted + (with_step1 - fitted)[rng.permutation(len(without))]
