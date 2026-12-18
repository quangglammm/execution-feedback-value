"""M0 pilot report: what the pilot says about the model, the max_tokens guard and the sample size.

    uv run python scripts/pilot_report.py \
        --step1 results/pilot/workbench.step1.jsonl --episodes results/pilot/workbench.episodes.jsonl \
        --out results/pilot/workbench.report.json

One benchmark per call (budgets and guards are per benchmark). Prints a summary and writes the same
numbers as JSON. It answers the M0 done-criteria in docs/PLAN.md:

  * is single-agent accuracy inside 40-60%? (else switch model)
  * what max_tokens guard keeps truncated calls under 0.5%?
  * what is sigma-hat of the per-query difference between two candidates, and so what N gives SE = 1 point?
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from feedback_value import records
from feedback_value.records import EpisodeRecord, Step1Record

BAND = (0.40, 0.60)  # single-agent accuracy the paper wants
TRUNCATION_TARGET = 0.005  # fewer than 0.5% of calls may hit the guard
TARGET_SE = 0.01  # one accuracy point
SIGMA_LIMIT_WORKBENCH = 0.25  # plan, M0: the power calculation assumes sigma <= 0.25 at N = 630
GUARD_HEADROOM, GUARD_ROUND = 1.25, 256  # the pilot is small, so keep some room above the exact minimum


# ------------------------------------------------------------------ small statistics


def token_summary(totals: list[int]) -> dict:
    return {
        "mean": round(float(np.mean(totals)), 1),
        "p50": round(float(np.percentile(totals, 50)), 1),
        "p95": round(float(np.percentile(totals, 95)), 1),
        "p99": round(float(np.percentile(totals, 99)), 1),
    }


def per_query_means(episodes: list[EpisodeRecord], value) -> dict[str, float]:
    """Average `value(episode)` over the seeds of each query: the query is the unit, not the run."""
    by_query: dict[str, list[float]] = defaultdict(list)
    for e in episodes:
        by_query[e.query_id].append(float(value(e)))
    return {q: sum(v) / len(v) for q, v in by_query.items()}


def mean_with_ci(per_query: dict[str, float]) -> dict:
    """Mean over queries with a normal 95% interval (standard error from the spread over queries)."""
    values = np.array(list(per_query.values()))
    mean = float(values.mean())
    if len(values) < 2:
        return {"mean": mean, "ci95": None, "n_queries": len(values)}
    half = 1.96 * float(values.std(ddof=1)) / math.sqrt(len(values))
    return {
        "mean": round(mean, 4),
        "ci95": [round(mean - half, 4), round(mean + half, 4)],
        "n_queries": len(values),
    }


# ------------------------------------------------------------------ accuracy and tokens


def single_agent_accuracy(episodes: list[EpisodeRecord]) -> dict:
    """`alone` is the single agent. Prefer the native arm (a clean run); the branch arm is the same
    agent continued from step 1, so it is the fallback when the pilot ran branch only."""
    for arm in ("native", "branch"):
        alone = [e for e in episodes if e.arm == arm and e.candidate == "alone"]
        if alone:
            stats = mean_with_ci(per_query_means(alone, lambda e: e.correct))
            in_band = BAND[0] <= stats["mean"] <= BAND[1]
            return {"arm": arm, **stats, "band": list(BAND), "mean_in_band": in_band}
    return {"arm": None, "note": "no `alone` episodes in the records"}


def per_cell_table(episodes: list[EpisodeRecord]) -> dict[str, dict]:
    """Accuracy and total tokens for every (arm, candidate)."""
    cells: dict[tuple[str, str], list[EpisodeRecord]] = defaultdict(list)
    for e in episodes:
        cells[(e.arm, e.candidate)].append(e)
    table = {}
    for (arm, candidate), eps in sorted(cells.items()):
        accuracy = mean_with_ci(per_query_means(eps, lambda e: e.correct))
        table[f"{arm}/{candidate}"] = {
            "n_episodes": len(eps),
            "accuracy": accuracy["mean"],
            "accuracy_ci95": accuracy["ci95"],
            "total_tokens": token_summary([e.tokens.total for e in eps]),
        }
    return table


def mean_extra_per_candidate(episodes: list[EpisodeRecord], key: str) -> dict[str, float]:
    """MuSiQue only: the mean of a number the environment logged in `extra`, per (arm, candidate)."""
    values: dict[str, list[float]] = defaultdict(list)
    for e in episodes:
        if e.extra.get(key) is not None:
            values[f"{e.arm}/{e.candidate}"].append(e.extra[key])
    return {k: round(sum(v) / len(v), 4) for k, v in sorted(values.items())}


# ------------------------------------------------------------------ truncation and the guard


def truncation_per_arm(episodes: list[EpisodeRecord]) -> dict[str, dict]:
    calls, cut = defaultdict(int), defaultdict(int)
    for e in episodes:
        calls[e.arm] += e.n_calls
        cut[e.arm] += e.truncated_calls
    return {
        arm: {
            "calls": calls[arm],
            "truncated": cut[arm],
            "rate": round(cut[arm] / calls[arm], 5) if calls[arm] else None,
            "under_target": cut[arm] / calls[arm] < TRUNCATION_TARGET if calls[arm] else None,
        }
        for arm in sorted(calls)
    }


def call_output_lengths(episodes: list[EpisodeRecord], step1s: list[Step1Record]) -> tuple[list[int], bool]:
    """Output tokens of individual model calls, and whether they are exact.

    Exact needs a per-call list on the episode record (`call_output_tokens`, see the report's
    proposal). Without it we approximate: step-1 calls are exact (one call each); every other call
    of an episode is taken to have that episode's average continuation length.
    """
    if episodes and all(getattr(e, "call_output_tokens", None) for e in episodes):
        return [n for e in episodes for n in e.call_output_tokens], True
    step1_output = {(s.query_id, s.step1_seed): s.tokens.output for s in step1s}
    lengths = list(step1_output.values())
    for e in episodes:
        own_output, own_calls = e.tokens.output, e.n_calls
        if e.arm == "branch":  # the shared step-1 call is already counted above
            own_output -= step1_output.get((e.query_id, e.step1_seed), 0)
            own_calls -= 1
        if own_calls > 0:
            lengths += [round(own_output / own_calls)] * own_calls
    return lengths, False


def smallest_guard(lengths: list[int], target: float = TRUNCATION_TARGET) -> int:
    """The smallest max_tokens for which fewer than `target` of the calls would reach it.

    A call is truncated when it produces `max_tokens` tokens, so with guard m the truncated calls
    are those of length >= m. We need fewer than target * n of them.
    """
    ordered = sorted(lengths, reverse=True)
    allowed = math.ceil(target * len(ordered)) - 1  # most calls that may reach the guard
    return ordered[allowed] + 1 if allowed < len(ordered) else 1


def guard_suggestion(
    episodes: list[EpisodeRecord], step1s: list[Step1Record], current_guard: int | None
) -> dict:
    lengths, exact = call_output_lengths(episodes, step1s)
    if not lengths:
        return {"note": "no calls to look at"}
    p995 = float(np.percentile(lengths, 99.5, method="higher"))
    smallest = smallest_guard(lengths)
    suggested = math.ceil(smallest * GUARD_HEADROOM / GUARD_ROUND) * GUARD_ROUND
    cut = sum(e.truncated_calls for e in episodes)
    out = {
        "n_calls_measured": len(lengths),
        "per_call_lengths_exact": exact,
        "output_tokens_per_call": {
            f"p{p}": float(np.percentile(lengths, p, method="higher")) for p in (50, 95, 99, 99.5)
        },
        "p99.5": p995,
        "smallest_guard": smallest,
        "suggested_max_tokens": suggested,
    }
    if cut:  # lengths are cut off at the pilot's guard, so anything above it is unseen
        out["warning"] = (
            f"{cut} calls hit the pilot's guard{f' ({current_guard})' if current_guard else ''}: lengths are "
            "censored there, so the suggestion is a lower bound. Rerun the pilot with a larger guard."
        )
    if not exact:
        out["note"] = "per-call lengths are approximated from episode totals; see the proposed record field"
    return out


# ------------------------------------------------------------------ sigma-hat and sample size


def sigma_of_differences(episodes: list[EpisodeRecord], arm: str) -> dict[str, dict]:
    """For each pair of candidates: the spread over queries of (success of a) - (success of b).

    Per query the success of a candidate is its mean over seeds. sigma-hat is the sample standard
    deviation of that difference. Implied N is what gives a standard error of one point:
    N = (sigma / 0.01)^2. With few seeds, sigma-hat includes seed noise, so it is an upper bound.
    """
    by_candidate: dict[str, dict[str, float]] = {}
    for candidate in sorted({e.candidate for e in episodes if e.arm == arm}):
        mine = [e for e in episodes if e.arm == arm and e.candidate == candidate]
        by_candidate[candidate] = per_query_means(mine, lambda e: e.correct)
    result = {}
    for a, b in itertools.combinations(by_candidate, 2):
        shared = sorted(by_candidate[a].keys() & by_candidate[b].keys())
        if len(shared) < 2:
            continue
        diffs = np.array([by_candidate[a][q] - by_candidate[b][q] for q in shared])
        sigma = float(diffs.std(ddof=1))
        result[f"{a} - {b}"] = {
            "n_queries": len(shared),
            "mean_difference": round(float(diffs.mean()), 4),
            "sigma_hat": round(sigma, 4),
            "n_for_se_1pt": math.ceil((sigma / TARGET_SE) ** 2),
        }
    return result


# ------------------------------------------------------------------ report


def build_report(
    step1s: list[Step1Record], episodes: list[EpisodeRecord], *, current_guard: int | None = None
) -> dict:
    benchmarks = sorted({e.benchmark for e in episodes})
    arms = sorted({e.arm for e in episodes})
    report = {
        "benchmark": benchmarks[0] if len(benchmarks) == 1 else benchmarks,
        "n_queries": len({e.query_id for e in episodes}),
        "n_episodes": len(episodes),
        "single_agent": single_agent_accuracy(episodes),
        "cells": per_cell_table(episodes),
        "truncation_per_arm": truncation_per_arm(episodes),
        "max_tokens_guard": guard_suggestion(episodes, step1s, current_guard),
        "sigma_of_candidate_differences": {arm: sigma_of_differences(episodes, arm) for arm in arms},
    }
    for key in ("recall_at_k", "contains_gold"):
        means = mean_extra_per_candidate(episodes, key)
        if means:
            report[key] = means
    return report


def print_report(r: dict) -> None:
    single = r["single_agent"]
    print(f"benchmark {r['benchmark']}: {r['n_queries']} queries, {r['n_episodes']} episodes")
    if single.get("arm"):
        verdict = "inside" if single["mean_in_band"] else "OUTSIDE"
        print(
            f"single-agent accuracy ({single['arm']} arm): {single['mean']:.3f}  95% CI {single['ci95']}"
            f"  -> {verdict} the {BAND[0]:.0%}-{BAND[1]:.0%} band"
        )
    print("\narm/candidate        episodes  accuracy   tokens: mean     p50     p95     p99")
    for cell, c in r["cells"].items():
        t = c["total_tokens"]
        tokens = f"{t['mean']:17.0f} {t['p50']:7.0f} {t['p95']:7.0f} {t['p99']:7.0f}"
        print(f"{cell:20} {c['n_episodes']:8}  {c['accuracy']:8.3f}   {tokens}")
    print("\ntruncated calls per arm:")
    for arm, t in r["truncation_per_arm"].items():
        status = "ok" if t["under_target"] else "ABOVE 0.5%"
        print(f"  {arm}: {t['truncated']}/{t['calls']} = {t['rate']}  ({status})")
    g = r["max_tokens_guard"]
    print(
        f"\nmax_tokens guard: smallest {g.get('smallest_guard')}, suggested {g.get('suggested_max_tokens')}"
        f"  (p99.5 of call outputs = {g.get('p99.5')}; exact lengths: {g.get('per_call_lengths_exact')})"
    )
    for key in ("warning", "note"):
        if key in g:
            print(f"  {key}: {g[key]}")
    for arm, pairs in r["sigma_of_candidate_differences"].items():
        print(f"\nsigma-hat of per-query differences ({arm} arm); N for SE = 1 point is (sigma/0.01)^2:")
        for pair, s in pairs.items():
            print(
                f"  {pair:24} sigma {s['sigma_hat']:.3f}  N = {s['n_for_se_1pt']}"
                f"  (diff {s['mean_difference']:+.3f})"
            )
    if "recall_at_k" in r:
        print("\nMuSiQue supporting-paragraph recall@k:", r["recall_at_k"])
    if "contains_gold" in r:
        print("\nMuSiQue answers containing the gold (looser than accuracy above):", r["contains_gold"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--step1", required=True)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, help="the guard the pilot ran with (for the warning text)")
    args = parser.parse_args()
    report = build_report(
        list(records.read_step1(args.step1)),
        list(records.read_episodes(args.episodes)),
        current_guard=args.max_tokens,
    )
    print_report(report)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
