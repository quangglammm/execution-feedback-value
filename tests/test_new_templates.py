"""H1 with held-out templates, on synthetic runs where we know what step 1 is worth."""

from __future__ import annotations

import json
from functools import partial

import numpy as np
import pytest

from feedback_value import records
from feedback_value.analysis.features import query_features, step1_features
from feedback_value.analysis.info_value import Settings, measure_info_value
from feedback_value.analysis.outcomes import build_outcomes
from feedback_value.h1.control import shuffle_step1
from feedback_value.new_templates import analyze as nt
from tests import synthetic

FAST = Settings(n_boot=200, n_splits=2, seed=1)


def runs(per_template: int = 5, **kwargs):
    step1, episodes = synthetic.make_runs(n_queries=200, seed=3, **kwargs)
    for q, r in enumerate(step1):
        r.group = f"template {q // per_template}"
    return step1, episodes


def test_no_template_is_ever_in_both_parts(monkeypatch):
    """Outer folds, inner tuning folds and the allowance: every fit and what it predicts share no template."""
    from feedback_value.analysis import policies

    outcomes = build_outcomes(*runs())
    template_of = {tuple(x): g for x, g in zip(query_and_id(outcomes.step1), outcomes.groups, strict=True)}
    fitted = {}
    real_fit, real_predict = policies.CandidateModels.fit, policies.CandidateModels.predict
    n_checked = 0

    def fit(self, x, *args):
        fitted[id(self)] = (self, {template_of[tuple(row)] for row in x})
        return real_fit(self, x, *args)

    def predict(self, x):
        nonlocal n_checked
        n_checked += 1
        assert not fitted[id(self)][1] & {template_of[tuple(row)] for row in x}
        return real_predict(self, x)

    monkeypatch.setattr(policies.CandidateModels, "fit", fit)
    monkeypatch.setattr(policies.CandidateModels, "predict", predict)
    x = query_and_id(outcomes.step1)
    nt.measure_on_new_templates(outcomes, x, x, FAST)
    assert n_checked >= FAST.n_splits * 5 * 3


def query_and_id(step1):
    """Features that identify the row, so the test above can look up its template."""
    return np.array([[float(r.query_id[1:]), 1.0] for r in step1])


def test_with_one_query_per_template_it_is_h1():
    outcomes = build_outcomes(*runs(per_template=1))
    outcomes.query_ids = outcomes.groups  # so both assign the folds in the same order
    ours = nt.measure_on_new_templates(
        outcomes, query_features(outcomes.step1), step1_features(outcomes.step1), FAST
    )
    h1 = measure_info_value(outcomes, query_features, step1_features, FAST)
    assert ours.delta == h1.delta and ours.allowance.tolist() == h1.allowance.tolist()


def test_a_signal_that_carries_over_is_found():
    result = nt.analyze(build_outcomes(*runs()), FAST, n_shuffles=19)
    assert result["shuffled_step1"]["p"] == 0.05
    assert result["decision"]["verdict"] == "supported"
    assert result["reading"].startswith("step 1 helps on new kinds of task")


def test_no_signal_is_a_null_only_with_a_passed_control():
    outcomes = build_outcomes(*runs(informative=False))
    run = partial(nt.analyze, outcomes, FAST, n_shuffles=2)
    assert run()["decision"]["verdict"] == "inconclusive"
    assert run(control={"passed": True})["decision"]["verdict"] == "null_bound"


def test_a_gain_that_a_shuffled_step_1_also_gives_does_not_count():
    delta = {"point": 0.01, "lower95_one_sided": 0.005, "ci90": [0.005, 0.015]}
    assert nt.judge(delta, True, {"passed": True}, {"passed": True})["verdict"] == "supported"
    assert nt.judge(delta, True, {"passed": True}, {"passed": False})["verdict"] == "inconclusive"


@pytest.mark.parametrize(
    "verdict, fallback, start",
    [
        ("supported", 0.9, "step 1 helps"),
        ("inconclusive", 0.0, "not settled"),
        ("null_bound", 0.6, "null, but mostly because"),
        ("null_bound", 0.5, "no gain found on new kinds"),
    ],
)
def test_reading_follows_the_document(verdict, fallback, start):
    assert nt.reading({"verdict": verdict}, fallback, "workbench").startswith(start)


def test_reading_flags_fallback_and_names_the_benchmark():
    assert "fell back" in nt.reading({"verdict": "supported"}, 0.6, "workbench")
    assert "fell back" not in nt.reading({"verdict": "supported"}, 0.4, "workbench")
    assert "linked questions" in nt.reading({"verdict": "null_bound"}, 0.0, "musique")


def test_shuffled_features_are_those_of_h1s_shuffled_records(monkeypatch):
    outcomes = build_outcomes(*runs())
    x_ol, x_cl = query_features(outcomes.step1), step1_features(outcomes.step1)
    seen = []
    monkeypatch.setattr(
        nt, "measure_on_new_templates", lambda o, x, x_shuffled, s: seen.append(x_shuffled) or Stub
    )
    nt.shuffled_gain(outcomes, x_ol, x_cl, FAST, draw=7)
    world = shuffle_step1(outcomes, np.random.default_rng(7))
    assert np.array_equal(seen[0], step1_features(world.step1))


class Stub:
    delta = {"point": 0.0}


def test_a_control_for_another_benchmark_is_refused(tmp_path):
    for name, rows in zip(("s.jsonl", "e.jsonl"), runs(), strict=True):
        for row in rows:
            records.append(tmp_path / name, row)
    settings = vars(Settings()) | {"embedder": "hashing"}
    control = tmp_path / "c.json"
    control.write_text(json.dumps({"benchmark": "workbench", "settings": settings, "passed": True}))
    with pytest.raises(SystemExit, match="control for workbench"):
        nt.main(["--step1", str(tmp_path / "s.jsonl"), "--episodes", str(tmp_path / "e.jsonl"),
                 "--control", str(control), "--out", str(tmp_path / "r.json")])  # fmt: skip


def test_command_line(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(nt.analyze, "__defaults__", ("hashing", None, 3, 1))
    for name, rows in zip(("s.jsonl", "e.jsonl"), runs(), strict=True):
        for row in rows:
            records.append(tmp_path / name, row)
    out = tmp_path / "r.json"
    nt.main(["--step1", str(tmp_path / "s.jsonl"), "--episodes", str(tmp_path / "e.jsonl"),
             "--out", str(out), "--splits", "1", "--boot", "50", "--workers", "2"])  # fmt: skip
    result = json.loads(out.read_text())
    assert f"reading: {result['reading']}" in capsys.readouterr().out
    assert result["n_queries"] == 200 and result["n_templates"] == 40
