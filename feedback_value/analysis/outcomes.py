"""Step 1 of the analysis: turn run records into an outcome table.

For every decision instance and every candidate continuation we want two numbers:
how often it was correct and how many tokens it cost, averaged over continuation seeds.
Everything downstream (policies, budgets, oracle) reads this table and nothing else.

A decision instance is one (query_id, step1_seed) pair on the branch arm: one shared
first step, from which all candidates were branched. If a query has several step-1
seeds it simply has several instances; `query_ids` keeps the grouping unit.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.analysis.cv import group_per_query, per_query_mean
from feedback_value.records import CANDIDATES, EpisodeRecord, Step1Record


@dataclass
class Outcomes:
    """acc[i, k] and cost[i, k] for instance i and candidate k (means over seeds)."""

    benchmark: str
    candidates: tuple[str, ...]
    query_ids: np.ndarray  # (n,) str, the grouping unit for CV and bootstrap
    step1: list[Step1Record]  # (n,) what a closed-loop policy gets to see
    acc: np.ndarray  # (n, K) mean correct
    acc_halves: np.ndarray  # (n, K, 2) the same mean over every other seed, for the oracle; nan if no seed
    cost: np.ndarray  # (n, K) mean total tokens, step 1 included
    n_seeds: np.ndarray  # (n, K) how many continuation seeds went into each cell
    n_incomplete: int = 0  # instances dropped because some candidate had no runs

    def __len__(self) -> int:
        return len(self.query_ids)

    @property
    def groups(self) -> np.ndarray:
        """(n,) the bootstrap's resampling unit: the record's group, or the query itself if it has none."""
        return np.array([r.group or r.query_id for r in self.step1])

    def take(self, rows: np.ndarray) -> Outcomes:
        """The same table restricted to some instances (rows are indices or a mask)."""
        rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
        return Outcomes(
            self.benchmark,
            self.candidates,
            self.query_ids[rows],
            [self.step1[i] for i in rows],
            self.acc[rows],
            self.acc_halves[rows],
            self.cost[rows],
            self.n_seeds[rows],
            self.n_incomplete,
        )

    def select(self, candidates: tuple[str, ...] | list[str]) -> Outcomes:
        """The same table restricted to some candidates (H2 uses this for its K=2 gate)."""
        cols = [self.candidates.index(c) for c in candidates]
        return Outcomes(
            self.benchmark,
            tuple(candidates),
            self.query_ids,
            self.step1,
            self.acc[:, cols],
            self.acc_halves[:, cols],
            self.cost[:, cols],
            self.n_seeds[:, cols],
            self.n_incomplete,
        )


def single_benchmark(step1: list[Step1Record], episodes: list[EpisodeRecord], name: str | None = None):
    """Keep one benchmark's records. Budgets are never matched across benchmarks."""
    found = sorted({r.benchmark for r in step1} | {e.benchmark for e in episodes})
    if name is None:
        if len(found) != 1:
            raise ValueError(f"records hold several benchmarks {found}; pick one with --benchmark")
        name = found[0]
    keep1 = [r for r in step1 if r.benchmark == name]
    keep2 = [e for e in episodes if e.benchmark == name]
    if not keep1 or not keep2:
        raise ValueError(f"no records for benchmark {name!r}; found {found}")
    return name, keep1, keep2


def build_outcomes(
    step1: list[Step1Record],
    episodes: list[EpisodeRecord],
    arm: str = "branch",
    candidates: tuple[str, ...] | None = None,
) -> Outcomes:
    """Average the episodes of one arm into an outcome table.

    arm="branch": instances are (query_id, step1_seed), and each episode is matched to
    its Step1Record. arm="native": runs started from scratch, so there is no step-1
    seed; each query is one instance (step1_seed 0) and carries its first Step1Record
    only so that query features can be computed.

    Only instances where every candidate has at least one run are kept; the number
    dropped is recorded so the report can say so.
    """
    first_step1: dict[tuple[str, int], Step1Record] = {}
    for r in step1:
        first_step1.setdefault((r.query_id, r.step1_seed if arm == "branch" else 0), r)

    cells: dict[tuple[str, int], dict[str, list[EpisodeRecord]]] = defaultdict(lambda: defaultdict(list))
    for e in episodes:
        if e.arm != arm:
            continue
        key = (e.query_id, (e.step1_seed or 0) if arm == "branch" else 0)
        cells[key][e.candidate].append(e)

    if candidates is None:
        seen = {c for per in cells.values() for c in per}
        candidates = tuple(c for c in CANDIDATES if c in seen)
    if not candidates:
        raise ValueError(f"no {arm} episodes found")

    keys = sorted(k for k in cells if k in first_step1)
    complete = [k for k in keys if all(c in cells[k] for c in candidates)]
    acc = np.zeros((len(complete), len(candidates)))
    acc_halves = np.full((len(complete), len(candidates), 2), np.nan)
    cost = np.zeros_like(acc)
    n_seeds = np.zeros_like(acc)
    for i, key in enumerate(complete):
        for j, c in enumerate(candidates):
            runs = sorted(cells[key][c], key=lambda e: e.seed)
            correct = [float(e.correct) for e in runs]
            acc[i, j] = np.mean(correct)
            for half in (0, 1):
                if correct[half::2]:
                    acc_halves[i, j, half] = np.mean(correct[half::2])
            cost[i, j] = np.mean([e.tokens.total for e in runs])
            n_seeds[i, j] = len(runs)

    benchmark = step1[0].benchmark if step1 else ""
    return Outcomes(
        benchmark,
        tuple(candidates),
        np.array([k[0] for k in complete]),
        [first_step1[k] for k in complete],
        acc,
        acc_halves,
        cost,
        n_seeds,
        n_incomplete=len(keys) - len(complete),
    )


def fixed_arm_table(outcomes: Outcomes) -> dict[str, dict[str, float]]:
    """Accuracy and cost of always playing one candidate (averaged per query first)."""
    table = {}
    for j, name in enumerate(outcomes.candidates):
        _, acc = per_query_mean(outcomes.acc[:, j], outcomes.query_ids)
        _, cost = per_query_mean(outcomes.cost[:, j], outcomes.query_ids)
        table[name] = {"acc": float(acc.mean()), "cost": float(cost.mean())}
    return table


def best_fixed_arm(table: dict[str, dict[str, float]]) -> str:
    return max(table, key=lambda name: table[name]["acc"])


def same_seed_oracle(outcomes: Outcomes) -> float:
    """Accuracy of the best candidate per instance, picked and scored on the same seeds.

    Too high: the luckiest of several equal candidates looks better than any of them (eight identical
    candidates that are right half of the time give 84% at four seeds). Reported as an upper limit only.
    """
    return float(per_query_mean(outcomes.acc.max(axis=1), outcomes.query_ids)[1].mean())


def oracle(outcomes: Outcomes) -> dict[str, np.ndarray] | None:
    """What perfect routing would give, without the luck: pick each instance's best candidate on half of the
    seeds, score it on the other half, and average over both directions. Per query: {"acc", "cost"}.

    Ties go to the candidate that is better overall. With few seeds the pick is sometimes wrong, so this is on
    the low side, and can even fall below the best fixed candidate; `same_seed_oracle` is on the high side.
    None if some cell has fewer than two seeds.
    """
    if np.isnan(outcomes.acc_halves).any():
        return None
    overall = np.array([row["acc"] for row in fixed_arm_table(outcomes).values()])
    rows = np.arange(len(outcomes))
    acc, cost = np.zeros(len(outcomes)), np.zeros(len(outcomes))
    for half in (0, 1):
        # `overall` is at most 1, so 1e-3 of it only ever breaks ties between seed means
        choice = (outcomes.acc_halves[:, :, half] + 1e-3 * overall).argmax(axis=1)
        acc += outcomes.acc_halves[rows, choice, 1 - half] / 2
        cost += outcomes.cost[rows, choice] / 2
    return {
        "acc": per_query_mean(acc, outcomes.query_ids)[1],
        "cost": per_query_mean(cost, outcomes.query_ids)[1],
    }


def routing_gain(outcomes: Outcomes, n_boot: int, seed: int) -> dict:
    """How much perfect routing could add over the best fixed candidate: the room for Delta_info."""
    table = fixed_arm_table(outcomes)
    best = best_fixed_arm(table)
    upper = same_seed_oracle(outcomes) - table[best]["acc"]
    perfect = oracle(outcomes)
    if perfect is None:
        return {"skipped": "needs at least two seeds per cell", "same_seed_upper_limit": upper}
    _, fixed = per_query_mean(outcomes.acc[:, outcomes.candidates.index(best)], outcomes.query_ids)
    groups = group_per_query(outcomes.query_ids, outcomes.groups)
    gain = bootstrap_mean(perfect["acc"] - fixed, n_boot, seed, groups)
    return {
        "oracle_acc": float(perfect["acc"].mean()),
        "oracle_cost": float(perfect["cost"].mean()),
        "gain": gain,
        "same_seed_upper_limit": upper,
    }
