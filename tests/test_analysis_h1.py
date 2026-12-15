"""H1 analysis on synthetic runs with known answers. Offline, a few seconds."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.analysis.cv import assign_folds, per_query_mean
from feedback_value.analysis.decision import decide
from feedback_value.analysis.features import query_features, step1_features
from feedback_value.analysis.info_value import Settings, measure_info_value
from feedback_value.analysis.outcomes import build_outcomes, fixed_arm_table, oracle
from feedback_value.analysis.policies import choose, realized, tune_lambda
from tests.synthetic import make_runs

FAST = Settings(n_boot=500, n_folds=5, n_inner=3, seed=1)


def info_value(informative: bool, seed: int = 0, n_queries: int = 160, settings: Settings = FAST):
    step1, episodes = make_runs(informative=informative, seed=seed, n_queries=n_queries)
    outcomes = build_outcomes(step1, episodes)
    return outcomes, measure_info_value(outcomes, query_features, step1_features, settings)


# ---------------------------------------------------------------- outcome table


def test_outcome_table_means_over_seeds():
    step1, episodes = make_runs(n_queries=10, n_seeds=4)
    outcomes = build_outcomes(step1, episodes)
    assert outcomes.acc.shape == (10, 3)
    assert np.allclose(outcomes.cost, 1000)
    first = [e for e in episodes if e.query_id == "q0" and e.candidate == "sc"]
    assert outcomes.acc[0, 1] == pytest.approx(np.mean([e.correct for e in first]))


def test_oracle_and_fixed_arms_are_ordered():
    outcomes, _ = info_value(informative=True)
    table = fixed_arm_table(outcomes)
    assert oracle(outcomes)["acc"] >= max(row["acc"] for row in table.values())


# ---------------------------------------------------------------- the headline estimates


def test_step1_flag_gives_clearly_positive_information_value():
    _, info = info_value(informative=True)
    assert info.delta["point"] > 0.3
    assert info.delta["lower95_one_sided"] > 0.2
    assert info.one_way_ok  # equal costs: neither policy bought its gain


@pytest.mark.parametrize("seed", [0, 1])
def test_uninformative_step1_gives_zero_and_ci_covers_zero(seed):
    """The query keyword decides, so pi_OL is already right; step 1 adds only noise."""
    _, info = info_value(informative=False, seed=seed)
    lo, hi = info.delta["ci90"]
    assert abs(info.delta["point"]) < 0.05
    assert lo <= 0 <= hi


# ---------------------------------------------------------------- budget matching


def test_lambda_tuning_hits_the_budget():
    rng = np.random.default_rng(0)
    n, k = 2000, 4
    base = np.array([1000.0, 2000.0, 3000.0, 5000.0])
    cost = base * rng.uniform(0.8, 1.2, size=(n, k))
    p = np.clip(rng.uniform(0.2, 0.6, size=(n, k)) + np.array([0.0, 0.1, 0.2, 0.3]), 0, 1)
    scale = cost.mean()
    for budget in (1500.0, 2500.0, 3500.0):
        lam = tune_lambda(p, cost, cost, scale, budget)
        spend = realized(cost, choose(p, cost, lam, scale)).mean()
        assert spend == pytest.approx(budget, rel=0.03)


def test_lambda_stays_zero_when_unconstrained_spend_is_already_under_budget():
    p = np.array([[0.9, 0.1], [0.8, 0.2]])
    cost = np.array([[100.0, 900.0], [100.0, 900.0]])
    assert tune_lambda(p, cost, cost, cost.mean(), budget=500.0) == 0.0


def test_one_way_rule_flags_when_ol_spends_less():
    # Costs differ by candidate; make the closed-loop policy's right answer the expensive one.
    step1, episodes = make_runs(informative=True, costs={"alone": 500, "sc": 1000, "verifier": 3000})
    outcomes = build_outcomes(step1, episodes)
    info = measure_info_value(outcomes, query_features, step1_features, FAST)
    assert info.cost_cl.mean() > info.cost_ol.mean()
    assert not info.one_way_ok
    decision = decide(info.delta, info.one_way_ok, control_passed=True)
    assert decision["verdict"] != "supported"


# ---------------------------------------------------------------- CV and bootstrap


def test_no_query_is_in_both_train_and_test():
    ids = np.repeat([f"q{i}" for i in range(50)], 3)  # three step-1 seeds per query
    folds = assign_folds(ids, 5, seed=0)
    for f in range(5):
        assert not set(ids[folds == f]) & set(ids[folds != f])
    assert len(set(folds)) == 5


def test_per_query_mean_counts_each_query_once():
    ids = np.array(["a", "a", "b"])
    unique, means = per_query_mean(np.array([0.0, 1.0, 1.0]), ids)
    assert list(unique) == ["a", "b"] and list(means) == [0.5, 1.0]


def test_bootstrap_lower_bound_on_known_mean():
    rng = np.random.default_rng(3)
    values = rng.normal(0.10, 0.20, size=400)  # true mean 0.10, se about 0.01
    out = bootstrap_mean(values, n_boot=2000, seed=0)
    assert out["point"] == pytest.approx(values.mean())
    assert out["lower95_one_sided"] == pytest.approx(0.10 - 1.645 * 0.01, abs=0.012)
    assert out["lower95_one_sided"] < out["point"] < out["ci90"][1]
    assert bootstrap_mean(values, 2000, 0) == out  # fixed seed, reproducible


# ---------------------------------------------------------------- decision rule


@pytest.mark.parametrize(
    "point, ci90, one_way, control, verdict, meaningful, null_bound",
    [
        (0.05, (0.02, 0.08), True, True, "supported", True, False),
        (0.02, (0.005, 0.035), True, True, "supported", False, False),
        (0.02, (0.005, 0.035), False, True, "inconclusive", False, False),  # bought gain
        (0.00, (-0.02, 0.02), True, True, "null_bound", False, True),
        (0.00, (-0.02, 0.02), True, False, "inconclusive", False, False),  # control failed
        (0.00, (-0.02, 0.02), True, None, "inconclusive", False, False),  # no control run
        (0.01, (-0.04, 0.05), True, True, "inconclusive", False, False),  # too wide
    ],
)
def test_decision_rule_table(point, ci90, one_way, control, verdict, meaningful, null_bound):
    lower = ci90[0]
    delta = {"point": point, "lower95_one_sided": lower, "ci90": list(ci90)}
    out = decide(delta, one_way, control)
    assert (out["verdict"], out["practically_meaningful"], out["null_bound"]) == (
        verdict,
        meaningful,
        null_bound,
    )


# ---------------------------------------------------------------- learners and CLI


def test_gbdt_learner_also_finds_the_flag():
    step1, episodes = make_runs(informative=True, n_queries=100)
    outcomes = build_outcomes(step1, episodes)
    s = Settings(learner="gbdt", n_boot=200, n_folds=3, n_inner=2)
    info = measure_info_value(outcomes, query_features, step1_features, s)
    assert info.delta["point"] > 0.2


def test_cli_writes_report_and_json(tmp_path, capsys):
    import json

    from feedback_value import records
    from feedback_value.h1.analyze import main

    step1, episodes = make_runs(informative=True, n_queries=60, native=True)
    c_step1, c_episodes = make_runs(informative=True, n_queries=40, seed=5, fault_injected=True)
    for path, items in [
        ("s1.jsonl", step1),
        ("ep.jsonl", episodes),
        ("c1.jsonl", c_step1),
        ("cep.jsonl", c_episodes),
    ]:
        for item in items:
            records.append(tmp_path / path, item)

    out = tmp_path / "out.json"
    main(
        ["--step1", str(tmp_path / "s1.jsonl"), "--episodes", str(tmp_path / "ep.jsonl"),
         "--control-step1", str(tmp_path / "c1.jsonl"), "--control-episodes", str(tmp_path / "cep.jsonl"),
         "--boot", "200", "--out", str(out)]
    )  # fmt: skip
    result = json.loads(out.read_text())
    assert result["decision"]["verdict"] == "supported"
    assert result["positive_control"]["passed"]
    assert "point" in result["delta_cl"]
    assert "verdict: supported" in capsys.readouterr().out


def test_partial_features_are_reusable():
    """H3 will pass its own feature function; any records -> matrix callable works."""
    step1, _ = make_runs(n_queries=5)
    no_obs = partial(step1_features, with_observation=False)
    assert no_obs(step1).shape[1] < step1_features(step1).shape[1]
