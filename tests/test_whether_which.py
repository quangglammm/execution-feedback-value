"""Whether-or-which on synthetic runs where we know which of the two step 1 reveals."""

from __future__ import annotations

import json

import numpy as np
import pytest

from feedback_value import records
from feedback_value.analysis.info_value import Settings
from feedback_value.analysis.outcomes import build_outcomes
from feedback_value.whether_which.analyze import analyze, main, read, real_variance, split_parts
from tests import synthetic

FAST = Settings(n_boot=200, n_splits=2, seed=1)


def outcomes_where(monkeypatch, success_rate, n_queries=200):
    """Runs whose success depends on (candidate, step-1 error); the query does not reveal the error."""
    monkeypatch.setattr(synthetic, "success_rate", success_rate)
    return build_outcomes(*synthetic.make_runs(n_queries=n_queries, informative=True, seed=3))


def test_an_error_that_hurts_every_candidate_is_read_as_whether(monkeypatch):
    # The candidates also differ from each other, but in the same way on every query.
    base = {"alone": 0.6, "sc": 0.7, "verifier": 0.8}
    outcomes = outcomes_where(monkeypatch, lambda c, error: base[c] - (0.4 if error else 0.0))
    full = analyze(outcomes, FAST)["step1_adds"]["full"]
    assert full["whether"]["ci90"][0] > 0.5
    assert abs(full["whether"]["point"] - 1) < 0.2  # the error is all there is to know
    assert full["auc"] > 0.65


def test_an_error_that_only_changes_the_best_candidate_is_read_as_which():
    outcomes = build_outcomes(*synthetic.make_runs(n_queries=200, informative=True, seed=3))
    result = analyze(outcomes, FAST)
    full = result["step1_adds"]["full"]
    assert full["which"]["ci90"][0] > 0.8
    assert full["whether_minus_which"]["ci90"][1] < 0 or full["whether"]["ci90"][0] <= 0
    assert result["reading"] != "whether, not which"


def test_the_router_predictor_finds_the_same_signal():
    outcomes = build_outcomes(*synthetic.make_runs(n_queries=200, informative=True, seed=3))
    full = analyze(outcomes, FAST, predictor="router")["step1_adds"]["full"]
    assert full["which"]["ci90"][0] > 0.5


def test_real_variance_leaves_out_seed_noise_and_fixed_differences(monkeypatch):
    base = {"alone": 0.2, "sc": 0.5, "verifier": 0.8}
    outcomes = outcomes_where(monkeypatch, lambda c, error: base[c], n_queries=2000)
    for part in ("whether", "which"):
        raw = split_parts(outcomes.acc)[part].var(axis=0).mean()
        assert raw > 0.01
        assert abs(real_variance(outcomes, part).mean()) < 0.003


def ci(lo, hi=1.0):
    return {"point": (lo + hi) / 2, "ci90": [lo, hi]}


@pytest.mark.parametrize(
    "variance_which, whether, which, difference, expected",
    [
        (0.1, 0.1, -0.1, 0.1, "whether, not which"),
        (0.1, 0.1, 0.1, 0.1, "both, but whether more than which"),
        (0.1, 0.1, -0.1, -0.1, "unclear: whether is predicted, but not clearly better than which"),
        (-0.1, 0.1, -0.1, 0.1, "nothing to know: no clear real differences between candidates"),
        (0.1, -0.1, 0.1, -0.1, "which, not whether"),
        (0.1, -0.1, -0.1, -0.1, "neither is clearly predicted"),
    ],
)
def test_reading_follows_the_document(variance_which, whether, which, difference, expected):
    assert read(ci(variance_which), ci(whether), ci(which), ci(difference)) == expected


def test_needs_two_seeds():
    outcomes = build_outcomes(*synthetic.make_runs(n_queries=20, n_seeds=1))
    with pytest.raises(ValueError, match="two seeds"):
        analyze(outcomes, FAST)


def test_command_line(tmp_path, capsys):
    step1, episodes = synthetic.make_runs(n_queries=40)
    for name, rows in (("s.jsonl", step1), ("e.jsonl", episodes)):
        for row in rows:
            records.append(tmp_path / name, row)
    out = tmp_path / "r.json"
    main(["--step1", str(tmp_path / "s.jsonl"), "--episodes", str(tmp_path / "e.jsonl"),
          "--out", str(out), "--splits", "1", "--boot", "50"])  # fmt: skip
    result = json.loads(out.read_text())
    assert f"Reading (from 'full'): {result['reading']}" in capsys.readouterr().out
    assert result["n_queries"] == 40 and np.isfinite(result["auc_query"])
