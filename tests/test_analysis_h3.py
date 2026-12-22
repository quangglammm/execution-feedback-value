"""Offline unit tests for H3 feature and uncertainty-telemetry ablations."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from feedback_value import records
from feedback_value.analysis.features import query_features, step1_features
from feedback_value.analysis.info_value import Settings, measure_info_value
from feedback_value.analysis.outcomes import build_outcomes
from feedback_value.h3.analyze import charge_side_tokens, run_h3
from feedback_value.h3.analyze import main as h3_cli
from feedback_value.records import Tokens
from tests.synthetic import make_runs

FAST = Settings(n_boot=200, n_folds=5, n_inner=3, seed=1, n_splits=2)


def test_h3_full_matches_h1_exactly():
    """H3's `full` policy and `pi_ol` must reproduce H1's exact accuracy, spend, and Delta_info."""
    step1, episodes = make_runs(informative=True, n_queries=120, seed=0)
    outcomes = build_outcomes(step1, episodes)
    h1 = measure_info_value(outcomes, query_features, step1_features, FAST)
    h3 = run_h3(outcomes, FAST)

    assert h3["allowance"] == pytest.approx(float(h1.allowance.mean()))
    assert h3["policies"]["pi_ol"]["acc"] == pytest.approx(float(h1.acc_ol.mean()))
    assert h3["policies"]["pi_ol"]["spend"] == pytest.approx(float(h1.cost_ol.mean()))
    assert h3["policies"]["full"]["acc"] == pytest.approx(float(h1.acc_cl.mean()))
    assert h3["policies"]["full"]["spend"] == pytest.approx(float(h1.cost_cl.mean()))
    assert h3["contrasts"]["full_vs_ol"]["point"] == pytest.approx(h1.delta["point"])
    assert h3["contrasts"]["full_vs_ol"]["ci90"] == pytest.approx(h1.delta["ci90"])


def test_observation_signal_shows_up_in_full_vs_no_obs():
    """In synthetic informative runs, only observation/flag differs, so full beats no_obs."""
    step1, episodes = make_runs(informative=True, n_queries=160, seed=2)
    outcomes = build_outcomes(step1, episodes)
    h3 = run_h3(outcomes, FAST)

    assert h3["contrasts"]["full_vs_no_obs"]["point"] > 0.25
    assert h3["contrasts"]["full_vs_no_obs"]["lower95_one_sided"] > 0.15
    assert h3["contrasts"]["flags_vs_ol"]["point"] > 0.25
    assert abs(h3["contrasts"]["no_obs_vs_ol"]["point"]) < 0.08


def test_uncertainty_signal_detected_and_side_tokens_charged():
    """When p_true decides the winning candidate, uncertainty beats pi_ol and pays p_true_tokens."""
    rng = np.random.default_rng(7)
    step1, episodes = make_runs(informative=False, n_queries=160, seed=7)
    # Remove query-keyword predictability and tie success to p_true instead
    p_by_q = {}
    new_step1 = []
    for i, r in enumerate(step1):
        high = bool(i % 2 == 0)
        p_val = 0.9 if high else 0.1
        p_by_q[r.query_id] = high
        new_step1.append(
            replace(
                r,
                query=f"generic task {i}",
                thought="plain step one",
                observation="plain ok",
                flags={"tool_error": False, "state_changed": False, "empty_result": False},
                logprob_mean=-0.05 if high else -0.8,
                entropy_mean=0.05 if high else 0.9,
                p_true=p_val,
                p_true_tokens=Tokens(input=200, output=5),
                probe_tokens=Tokens(input=500, output=50),
            )
        )
    new_episodes = []
    for e in episodes:
        high = p_by_q[e.query_id]
        best = "alone" if high else "verifier"
        prob = 0.92 if e.candidate == best else 0.20
        new_episodes.append(replace(e, correct=bool(rng.random() < prob)))

    outcomes = build_outcomes(new_step1, new_episodes)
    charged, mean_side = charge_side_tokens(outcomes, ("p_true_tokens",))
    assert mean_side == pytest.approx(205.0)
    assert np.allclose(charged.cost - outcomes.cost, 205.0)

    h3 = run_h3(outcomes, FAST)
    assert h3["contrasts"]["uncertainty_vs_ol"]["point"] > 0.25
    assert h3["contrasts"]["uncertainty_vs_ol"]["lower95_one_sided"] > 0.15
    assert h3["policies"]["uncertainty"]["mean_side_tokens"] == pytest.approx(205.0)
    assert h3["policies"]["uncertainty"]["spend"] == pytest.approx(1205.0)
    assert h3["policies"]["uncertainty_probe"]["mean_side_tokens"] == pytest.approx(755.0)
    assert h3["policies"]["uncertainty_free"]["mean_side_tokens"] == pytest.approx(0.0)
    # B* must come from uncharged pi_ol (1000 tokens), not charged uncertainty
    assert h3["allowance"] == pytest.approx(1000.0)
    assert not h3["policies"]["uncertainty"]["spend_ok"]  # 1205 > 1000


def test_h3_cli_writes_json(tmp_path, capsys):
    step1, episodes = make_runs(informative=True, n_queries=60, seed=3)
    for name, items in (("step1.jsonl", step1), ("episodes.jsonl", episodes)):
        for item in items:
            records.append(tmp_path / name, item)
    out = tmp_path / "h3.json"
    h3_cli(
        [
            "--step1",
            str(tmp_path / "step1.jsonl"),
            "--episodes",
            str(tmp_path / "episodes.jsonl"),
            "--splits",
            "2",
            "--boot",
            "200",
            "--out",
            str(out),
        ]
    )
    data = json.loads(out.read_text())
    assert "full_vs_no_obs" in data["contrasts"]
    assert "full_vs_uncertainty" in data["contrasts"]
    assert "H3 on" in capsys.readouterr().out
