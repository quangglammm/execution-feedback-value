"""H1 analysis on synthetic runs with known answers. Offline, a few seconds."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from feedback_value import records
from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.analysis.cv import assign_folds, per_query_mean
from feedback_value.analysis.decision import decide
from feedback_value.analysis.features import query_features, step1_features
from feedback_value.analysis.info_value import Settings, measure_info_value
from feedback_value.analysis.outcomes import (
    build_outcomes,
    fixed_arm_table,
    oracle,
    routing_gain,
    same_seed_oracle,
)
from feedback_value.analysis.policies import choose, realized, tune_lambda
from feedback_value.h1.analyze import main as analyze_cli
from feedback_value.h1.control import main as run_control_cli
from feedback_value.records import CANDIDATES
from tests.synthetic import make_runs

FAST = Settings(n_boot=500, n_folds=5, n_inner=3, seed=1, n_splits=2)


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
    assert oracle(outcomes)["acc"].mean() >= max(row["acc"] for row in table.values())


def equal_candidates(n_queries: int, n_seeds: int):
    """Eight candidates that are all right half of the time, whatever the query: routing cannot help."""
    rng = np.random.default_rng(0)
    step1, episodes = make_runs(n_queries=n_queries, n_seeds=n_seeds)
    one_arm = [e for e in episodes if e.candidate == "alone"]
    episodes = [
        replace(e, candidate=c, correct=bool(rng.random() < 0.5)) for c in CANDIDATES for e in one_arm
    ]
    return build_outcomes(step1, episodes)


def test_perfect_routing_gains_nothing_when_all_candidates_are_equal():
    outcomes = equal_candidates(n_queries=2000, n_seeds=4)
    assert same_seed_oracle(outcomes) == pytest.approx(0.84, abs=0.02)  # luck, not skill
    assert oracle(outcomes)["acc"].mean() == pytest.approx(0.5, abs=0.02)
    gain = routing_gain(outcomes, n_boot=200, seed=0)
    assert abs(gain["gain"]["point"]) < 0.03 and gain["same_seed_upper_limit"] > 0.3


def test_perfect_routing_finds_a_real_gain():
    """The right candidate (90%) depends on the query; always playing one gives about 55%."""
    step1, episodes = make_runs(informative=True, n_queries=400)
    gain = routing_gain(build_outcomes(step1, episodes), n_boot=200, seed=0)
    assert gain["gain"]["ci90"][0] > 0.2
    assert gain["gain"]["point"] <= gain["same_seed_upper_limit"]


def test_one_seed_is_not_enough_for_the_oracle():
    outcomes = equal_candidates(n_queries=10, n_seeds=1)
    assert oracle(outcomes) is None and "skipped" in routing_gain(outcomes, n_boot=10, seed=0)


# ---------------------------------------------------------------- the headline estimates


def test_step1_flag_gives_clearly_positive_information_value():
    _, info = info_value(informative=True)
    assert info.delta["point"] > 0.3
    assert info.delta["lower95_one_sided"] > 0.2
    assert info.spend_ok and info.extra_spend == 0  # equal costs: neither policy bought its gain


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


def test_a_gain_counts_when_the_query_only_router_chose_not_to_spend():
    """The case an earlier rule ("pi_OL must spend at least as much") always rejected: `alone` is the
    cheapest arm and usually the best one, so pi_OL stays with it and every escalation costs more."""
    step1, episodes = make_runs(informative=True, costs={"alone": 500, "sc": 1000, "verifier": 1000})
    info = measure_info_value(build_outcomes(step1, episodes), query_features, step1_features, FAST)
    info.cost_ol[:] = 500  # pi_OL turned its allowance down
    assert info.extra_spend > 0 and info.spend_ok
    assert decide(info.delta, info.spend_ok, control_passed=True)["verdict"] == "supported"


def test_a_gain_does_not_count_when_pi_cl_overspends_the_allowance():
    _, info = info_value(informative=True)
    info.cost_cl[:] = info.allowance * 1.01
    assert not info.spend_ok
    assert decide(info.delta, info.spend_ok, control_passed=True)["verdict"] == "inconclusive"


def test_pi_cl_is_held_to_the_allowance_when_its_favourite_arm_is_expensive():
    step1, episodes = make_runs(informative=True, costs={"alone": 500, "sc": 1000, "verifier": 3000})
    info = measure_info_value(build_outcomes(step1, episodes), query_features, step1_features, FAST)
    assert info.cost_cl.mean() <= 1.05 * info.allowance.mean()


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


def test_bootstrap_over_groups_is_not_fooled_by_copies():
    """40 independent values, each repeated 10 times, carry the information of 40 values, not 400."""
    values = np.random.default_rng(4).normal(0.1, 0.2, size=40)
    copies, groups = np.repeat(values, 10), np.repeat([f"t{i}" for i in range(40)], 10)
    honest = bootstrap_mean(values, 2000, 0)
    grouped = bootstrap_mean(copies, 2000, 0, groups)
    assert grouped["se"] == pytest.approx(honest["se"], rel=0.1)
    assert grouped["n_groups"] == 40 and grouped["n_queries"] == 400
    assert bootstrap_mean(copies, 2000, 0)["se"] < 0.4 * honest["se"]  # the mistake: queries as independent


def test_bootstrap_weighs_groups_by_size():
    values, groups = np.array([1.0, 1.0, 1.0, 0.0]), np.array(["big", "big", "big", "small"])
    out = bootstrap_mean(values, 4000, 0, groups)
    assert out["point"] == 0.75
    assert out["ci90"] == [0.0, 1.0]  # some draws hold only one of the two groups


def test_info_value_resamples_the_groups_on_the_records():
    step1, episodes = make_runs(n_queries=60)
    for r in step1:
        r.group = f"template {int(r.query_id[1:]) % 6}"
    info = measure_info_value(build_outcomes(step1, episodes), query_features, step1_features, FAST)
    assert info.delta["n_queries"] == 60 and info.delta["n_groups"] == 6


def test_estimate_is_the_average_over_the_splits():
    """Two splits give, query by query, the average of the two analyses with one split each."""
    outcomes, both = info_value(informative=False, n_queries=60)
    first, second = (
        measure_info_value(outcomes, query_features, step1_features, replace(FAST, n_splits=1, seed=seed))
        for seed in (FAST.seed, FAST.seed + 1)
    )
    assert list(first.splits[0].folds) != list(second.splits[0].folds)
    assert np.allclose(both.acc_cl, (first.acc_cl + second.acc_cl) / 2)
    assert np.allclose(both.allowance, (first.allowance + second.allowance) / 2)
    assert both.delta_per_split == [first.delta["point"], second.delta["point"]]
    assert both.delta["point"] == pytest.approx(np.mean(both.delta_per_split))


# ---------------------------------------------------------------- decision rule


@pytest.mark.parametrize(
    "point, ci90, spend_ok, control, verdict, meaningful, null_bound",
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
def test_decision_rule_table(point, ci90, spend_ok, control, verdict, meaningful, null_bound):
    lower = ci90[0]
    delta = {"point": point, "lower95_one_sided": lower, "ci90": list(ci90)}
    out = decide(delta, spend_ok, control)
    assert (out["verdict"], out["practically_meaningful"], out["null_bound"]) == (
        verdict,
        meaningful,
        null_bound,
    )


# ---------------------------------------------------------------- learners and CLI


def test_gbdt_learner_also_finds_the_flag():
    step1, episodes = make_runs(informative=True, n_queries=100)
    outcomes = build_outcomes(step1, episodes)
    s = Settings(learner="gbdt", n_boot=200, n_folds=3, n_inner=2, n_splits=1)
    info = measure_info_value(outcomes, query_features, step1_features, s)
    assert info.delta["point"] > 0.2


def write_runs(folder, step1, episodes) -> list[str]:
    """Write the records and return the --step1/--episodes arguments that point at them."""
    for name, items in (("step1.jsonl", step1), ("episodes.jsonl", episodes)):
        for item in items:
            records.append(folder / name, item)
    return ["--step1", str(folder / "step1.jsonl"), "--episodes", str(folder / "episodes.jsonl")]


def test_cli_writes_report_and_json(tmp_path, capsys):
    """The control's own command, then the analysis that reads its result."""
    fast = ["--boot", "200", "--splits", "2"]
    main_runs = write_runs(tmp_path / "main", *make_runs(informative=True, n_queries=60, native=True))
    control_runs = write_runs(tmp_path / "control", *make_runs(n_queries=60, seed=5, fault_injected=True))
    control, out = tmp_path / "control.json", tmp_path / "out.json"

    run_control_cli([*control_runs, *fast, "--draws", "2", "--out", str(control)])
    analyze_cli([*main_runs, *fast, "--control", str(control), "--out", str(out)])

    result = json.loads(out.read_text())
    assert result["decision"]["verdict"] == "supported"
    assert result["positive_control"]["passed"] == json.loads(control.read_text())["passed"]
    assert len(result["delta_info_per_split"]) == 2
    assert "point" in result["delta_cl"]
    assert "verdict: supported" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="other settings"):  # a control of another analysis proves nothing
        analyze_cli(
            [*main_runs, "--boot", "200", "--splits", "1", "--control", str(control), "--out", str(out)]
        )


def test_partial_features_are_reusable():
    """H3 will pass its own feature function; any records -> matrix callable works."""
    step1, _ = make_runs(n_queries=5)
    no_obs = partial(step1_features, with_observation=False)
    assert no_obs(step1).shape[1] < step1_features(step1).shape[1]
