"""The positive control on synthetic runs: it finds what is planted and nothing when step 1 is shuffled."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from feedback_value.analysis.info_value import Settings
from feedback_value.analysis.outcomes import best_fixed_arm, build_outcomes, fixed_arm_table
from feedback_value.h1.control import injected, plant, run_control, shuffle_step1, value_of_knowing
from tests.synthetic import make_runs

FAST = Settings(n_boot=200, n_splits=2)


def control_outcomes(n_queries: int = 200):
    """Every candidate is right 60% of the time, whatever the query and step 1 say: nothing to find yet."""
    step1, episodes = make_runs(n_queries=n_queries, fault_injected=True)
    rng = np.random.default_rng(0)
    return build_outcomes(step1, [replace(e, correct=bool(rng.random() < 0.6)) for e in episodes])


def test_planting_only_removes_successes_and_only_where_it_should():
    outcomes = control_outcomes()
    planted = plant(outcomes, loss=1.0, rng=np.random.default_rng(0))
    best = outcomes.candidates.index(best_fixed_arm(fixed_arm_table(outcomes)))
    others = [k for k in range(len(outcomes.candidates)) if k != best]
    error = injected(outcomes)
    assert error.any() and not error.all()
    assert (planted.acc[error][:, others] == 0).all() and (planted.acc[~error, best] == 0).all()
    assert (planted.acc[error, best] == outcomes.acc[error, best]).all()
    assert (planted.acc[~error][:, others] == outcomes.acc[~error][:, others]).all()


def test_no_loss_plants_nothing():
    outcomes = control_outcomes()
    assert (plant(outcomes, loss=0.0, rng=np.random.default_rng(0)).acc == outcomes.acc).all()


def test_planting_makes_the_error_worth_knowing():
    outcomes = control_outcomes()
    planted = plant(outcomes, loss=0.5, rng=np.random.default_rng(0))
    assert value_of_knowing(planted) > value_of_knowing(outcomes) + 0.05


def test_shuffling_moves_step1_but_not_the_query():
    outcomes = control_outcomes()
    shuffled = shuffle_step1(outcomes, np.random.default_rng(0))
    assert [r.query for r in shuffled.step1] == [r.query for r in outcomes.step1]
    assert [r.query_id for r in shuffled.step1] == list(outcomes.query_ids)
    assert sorted(r.observation for r in shuffled.step1) == sorted(r.observation for r in outcomes.step1)
    assert [r.observation for r in shuffled.step1] != [r.observation for r in outcomes.step1]


@pytest.mark.parametrize("loss, passes", [(0.8, True), (0.0, False)])
def test_control_passes_only_if_there_is_something_to_find(monkeypatch, loss, passes):
    monkeypatch.setattr("feedback_value.h1.control.LOSS", loss)
    result = run_control(control_outcomes(), FAST, "hashing", n_draws=3)
    assert result["false_alarms"] == 0
    assert result["passed"] is passes
