"""H1 with whole templates held out, on synthetic runs with known answers."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from feedback_value import records
from feedback_value.analysis.features import query_features, step1_features
from feedback_value.analysis.info_value import Settings, measure_info_value, run_split
from feedback_value.analysis.outcomes import build_outcomes
from feedback_value.new_templates.analyze import analyze, main, read
from tests.synthetic import CANDIDATES, make_runs

FAST = Settings(n_boot=200, n_splits=2, seed=1)
PER_TEMPLATE = 10


def templated(informative=False, by_template=False, n_queries=200):
    """make_runs with ten queries per template, the template's name in the query.

    With `by_template`, the right candidate depends on the template alone, in a way its name does not explain.
    """
    step1, episodes = make_runs(n_queries=n_queries, informative=informative, seed=3)
    template = {r.query_id: i // PER_TEMPLATE for i, r in enumerate(step1)}
    step1 = [
        replace(r, group=f"t{template[r.query_id]}", query=f"template{template[r.query_id]} {r.query}")
        for r in step1
    ]
    if by_template:
        rng = np.random.default_rng(0)
        right = rng.choice(CANDIDATES, size=max(template.values()) + 1)
        episodes = [
            replace(
                e, correct=bool(rng.random() < (0.9 if e.candidate == right[template[e.query_id]] else 0.2))
            )
            for e in episodes
        ]
    return step1, episodes


def test_shared_folds_reproduce_h1():
    outcomes = build_outcomes(*templated(informative=True))
    h1 = measure_info_value(outcomes, query_features, step1_features, FAST)
    shared = analyze(outcomes, FAST)["folds"]["shared"]
    assert shared["delta_info"] == h1.delta
    assert shared["spend_cl"] == pytest.approx(h1.cost_cl.mean())
    assert shared["delta_info_per_split"] == pytest.approx(h1.delta_per_split)


def test_no_template_is_in_both_parts_not_even_inside_the_training_part(monkeypatch):
    from feedback_value.analysis import policies

    outcomes = build_outcomes(*templated())
    by_template = replace(outcomes, query_ids=outcomes.groups)
    seen = []
    original = policies.inner_folds

    def spy(table, rows, n_inner, seed):
        folds = original(table, rows, n_inner, seed)
        seen.append((outcomes.groups[rows], folds))
        return folds

    monkeypatch.setattr(policies, "inner_folds", spy)
    x = query_features(outcomes.step1)
    split = run_split(by_template, x, x, FAST)
    assert len(seen) >= FAST.n_folds
    for groups, folds in [(outcomes.groups, split.folds), *seen]:
        assert all(len(set(folds[groups == g])) == 1 for g in np.unique(groups))


def test_a_step1_signal_is_still_found_on_new_templates():
    result = analyze(build_outcomes(*templated(informative=True)), FAST)
    assert result["folds"]["new"]["delta_info"]["point"] > 0.25
    assert result["reading"] == "step 1 helps on new templates"


def test_a_router_that_only_knows_templates_loses_its_gain_on_new_ones():
    result = analyze(build_outcomes(*templated(by_template=True)), FAST)
    assert result["query_router_gain_from_seen_templates"]["lower95_one_sided"] > 0.1
    assert result["n_groups"] == 20 and result["largest_group"] == PER_TEMPLATE


@pytest.mark.parametrize(
    "lo, hi, spend_ok, expected",
    [
        (0.001, 0.05, True, "step 1 helps on new templates"),
        (0.001, 0.05, False, "not settled: a gain, but over the allowance"),
        (-0.02, 0.02, True, "no gain of 3 points on new templates"),
        (-0.02, 0.04, True, "not settled"),
        (-0.05, 0.01, True, "not settled"),
    ],
)
def test_reading_follows_the_document(lo, hi, spend_ok, expected):
    assert read({"ci90": [lo, hi]}, spend_ok) == expected


def test_command_line(tmp_path, capsys):
    step1, episodes = templated(n_queries=60)
    for name, rows in (("s.jsonl", step1), ("e.jsonl", episodes)):
        for row in rows:
            records.append(tmp_path / name, row)
    out = tmp_path / "r.json"
    main(["--step1", str(tmp_path / "s.jsonl"), "--episodes", str(tmp_path / "e.jsonl"),
          "--out", str(out), "--splits", "1", "--boot", "50"])  # fmt: skip
    assert f"Reading (from 'new'): {json.loads(out.read_text())['reading']}" in capsys.readouterr().out
