"""scripts/pilot_report.py on synthetic records whose answers are worked out by hand."""

from __future__ import annotations

import json
import math

import pytest

from feedback_value.records import EpisodeRecord, Step1Record, Tokens
from scripts import pilot_report as pr


def episode(query, candidate, seed, correct, *, total=100, output=40, calls=2, cut=0, arm="branch", **kw):
    tokens = Tokens(input=total - output, output=output)
    return EpisodeRecord(
        "fake", query, arm, candidate, seed, 0 if arm == "branch" else None, correct, tokens, calls, cut, **kw
    )


def step1(query, output=10):
    return Step1Record("fake", query, "q", 0, "", None, None, None, {}, Tokens(30, 0, output, 0))


def two_candidates():
    """10 queries x 2 seeds. `alone` solves queries 0-4, `sc` solves 0-6."""
    eps = []
    for q in range(10):
        for seed in range(2):
            eps.append(episode(f"q{q}", "alone", seed, q < 5))
            eps.append(episode(f"q{q}", "sc", seed, q < 7))
    return eps


def test_single_agent_accuracy_and_its_interval_by_hand():
    s = pr.single_agent_accuracy(two_candidates())
    # 5 of 10 queries solved: per-query means are 0/1, sd = sqrt(10 * 0.25 / 9), se = sd / sqrt(10)
    half = 1.96 * math.sqrt(10 * 0.25 / 9) / math.sqrt(10)
    assert s["arm"] == "branch" and s["mean"] == 0.5 and s["mean_in_band"]
    assert s["ci95"] == [round(0.5 - half, 4), round(0.5 + half, 4)]
    low = [episode(f"q{q}", "alone", 0, q < 2, arm="native") for q in range(10)]
    assert pr.single_agent_accuracy(low) | {} == pr.single_agent_accuracy(
        low
    )  # native preferred when present
    assert (
        pr.single_agent_accuracy(low)["arm"] == "native" and not pr.single_agent_accuracy(low)["mean_in_band"]
    )


def test_sigma_hat_and_implied_n_by_hand():
    pairs = pr.sigma_of_differences(two_candidates(), "branch")
    d = pairs["alone - sc"]
    # per-query difference: -1 for queries 5 and 6, 0 elsewhere.
    # mean -0.2, variance (2 * 0.8^2 + 8 * 0.2^2) / 9
    sigma = math.sqrt((2 * 0.64 + 8 * 0.04) / 9)
    assert d["mean_difference"] == -0.2 and d["sigma_hat"] == round(sigma, 4)
    assert d["n_for_se_1pt"] == math.ceil((sigma / 0.01) ** 2) == 1778


def test_token_percentiles_by_hand():
    eps = [episode("q", "alone", i, True, total=100 * (i + 1)) for i in range(20)]  # 100, 200, ..., 2000
    t = pr.token_summary([e.tokens.total for e in eps])
    assert t == {"mean": 1050.0, "p50": 1050.0, "p95": 1905.0, "p99": 1981.0}
    cell = pr.per_cell_table(eps)["branch/alone"]
    assert cell["n_episodes"] == 20 and cell["total_tokens"]["p50"] == 1050.0


def test_smallest_guard_is_the_least_value_under_half_a_percent():
    assert pr.smallest_guard(list(range(1, 201))) == 201  # n = 200: none may reach the guard
    assert pr.smallest_guard(list(range(1, 202))) == 201  # n = 201: one may (1 < 1.005)
    assert (
        pr.smallest_guard(list(range(1, 402))) == 400
    )  # n = 401: two may (2 < 2.005), the top two are 401, 400
    assert pr.smallest_guard([5]) == 6


def test_guard_from_per_call_lengths_exact_and_approximate():
    eps = [episode(f"q{i}", "alone", 0, True) for i in range(5)]
    # approximation: each branch episode has 40 output tokens, 10 of them from step 1, over 1 further call
    approx = pr.guard_suggestion(eps, [step1(f"q{i}") for i in range(5)], current_guard=None)
    assert approx["per_call_lengths_exact"] is False and "note" in approx
    assert approx["output_tokens_per_call"]["p50"] == 30.0

    for e in eps:  # with the proposed per-call field on the record the lengths are exact
        e.call_output_tokens = [100, 200, 300]  # type: ignore[attr-defined]
    lengths, exact = pr.call_output_lengths(eps, [])
    assert exact and sorted(lengths) == [100] * 5 + [200] * 5 + [300] * 5
    assert pr.guard_suggestion(eps, [], None)["smallest_guard"] == 301


def test_truncation_warning_and_rates_per_arm():
    eps = [episode(f"q{i}", "alone", 0, True, cut=1 if i == 0 else 0, calls=10) for i in range(10)]
    eps += [episode(f"q{i}", "alone", 0, True, arm="native", calls=10) for i in range(10)]
    t = pr.truncation_per_arm(eps)
    assert t["branch"]["rate"] == 0.01 and not t["branch"]["under_target"]
    assert t["native"]["rate"] == 0.0 and t["native"]["under_target"]
    g = pr.guard_suggestion(eps, [], current_guard=2048)
    assert "warning" in g and "2048" in g["warning"]


def test_logged_extras_per_candidate_and_full_report_roundtrip(tmp_path):
    eps = two_candidates()
    for e in eps:
        e.extra["recall_at_k"] = 1.0 if e.candidate == "sc" else 0.5
        e.extra["contains_gold"] = e.correct or e.query_id == "q9"
    report = pr.build_report([step1(f"q{q}") for q in range(10)], eps)
    assert report["recall_at_k"] == {"branch/alone": 0.5, "branch/sc": 1.0}
    assert report["contains_gold"] == {"branch/alone": 0.6, "branch/sc": 0.8}
    assert report["n_queries"] == 10 and report["single_agent"]["mean"] == 0.5
    json.dumps(report)  # serialisable
    pr.print_report(report)


@pytest.mark.parametrize("n_queries", [0, 1])
def test_too_few_queries_does_not_crash(n_queries):
    eps = [episode(f"q{i}", "alone", 0, True) for i in range(n_queries)]
    report = pr.build_report([], eps)
    assert report["n_queries"] == n_queries
