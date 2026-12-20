"""The uncertainty block H3's competitor sees: known values, and missing ones marked as missing."""

from __future__ import annotations

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np

from feedback_value import records
from feedback_value.analysis.features import token_stats, uncertainty_features
from feedback_value.records import Step1Record, Tokens
from feedback_value.runtime.llm import logprob_stats
from tests.synthetic import make_runs

LN2, LN4 = math.log(2), math.log(4)

# Column positions: seven values, then the seven missing indicators in the same order.
N_VALUES = 7
SEQUENCE, LOWEST, HIGHEST, P_TRUE = 3, 4, 5, 6

# Four tokens with a known answer. Alternatives are not normalised (their probabilities sum to 0.2 and 0.4),
# so the entropy only comes out right if they are renormalised first.
TOKENS = [
    ["a", -1.0, [["a", -2.3], ["b", -2.3]]],  # two equal alternatives: entropy ln 2
    ["b", -0.5, [["b", math.log(0.1)]] * 4],  # four equal alternatives: entropy ln 4
    ["c", -3.0, []],  # no alternatives: skipped for the entropy
    ["d", -0.25, [["d", -0.25]]],  # one alternative: entropy 0
]


def test_token_stats_on_a_hand_computed_example():
    sequence, lowest, highest = token_stats(TOKENS)
    assert math.isclose(sequence, -1.0 - 0.5 - 3.0 - 0.25)  # sum of the sampled tokens' logprobs
    assert lowest == -3.0  # the lowest sampled logprob, whether or not it has alternatives
    assert math.isclose(highest, LN4)


def test_token_stats_skip_tokens_without_alternatives():
    no_alts = [["a", -1.0, []], ["b", -2.0, None]]
    assert token_stats(no_alts) == (-3.0, -2.0, None)  # entropy is missing, the logprobs are not
    one_alt = [["a", -1.0, []], ["b", -2.0, [["b", -2.0], ["c", -2.0]]]]
    assert math.isclose(token_stats(one_alt)[2], LN2)  # the token without alternatives does not pull it to 0


def test_token_stats_are_missing_for_none_and_empty():
    assert token_stats(None) == (None, None, None)
    assert token_stats([]) == (None, None, None)


def test_mean_of_per_token_entropies_agrees_with_the_runtime_definition():
    """Analysis may not import runtime, so its entropy is a copy of `logprob_stats`: no drifting apart."""
    runtime_tokens = [
        SimpleNamespace(logprob=lp, top_logprobs=[SimpleNamespace(logprob=a[1]) for a in alts])
        for _, lp, alts in TOKENS
    ]
    runtime_logprob_mean, runtime_entropy_mean = logprob_stats(runtime_tokens)
    per_token_entropy = [token_stats([tok])[2] for tok in TOKENS]  # one token at a time: its own entropy
    mean_entropy = np.mean([h for h in per_token_entropy if h is not None])
    assert math.isclose(mean_entropy, runtime_entropy_mean)
    assert math.isclose(token_stats(TOKENS)[0] / len(TOKENS), runtime_logprob_mean)


def test_uncertainty_block_shape_values_and_missing_indicators():
    step1_records, _ = make_runs(n_queries=3)
    full = dataclasses.replace(
        step1_records[0],
        logprob_mean=-0.5,
        entropy_mean=1.5,
        verbalized_confidence=0.7,
        hedge_rate=0.1,
        entity_in_context=True,
        token_logprobs=[["a", -1.0, [["a", math.log(0.5)], ["b", math.log(0.5)]]], ["b", -0.5, []]],
        p_true=0.25,
        probe_tokens=Tokens(10, 0, 5),
    )
    partial = dataclasses.replace(step1_records[1], logprob_mean=-1.0, entity_in_context=False)
    x = uncertainty_features([full, partial, step1_records[2]])
    assert x.shape == (3, 2 * N_VALUES)
    assert np.allclose(x[0], [-0.5, 1.5, 0.1, -math.log1p(1.5), -1.0, LN2, 0.25, *[0] * N_VALUES])
    assert np.allclose(x[1], [-1.0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    assert np.allclose(x[2], [0] * N_VALUES + [1] * N_VALUES)
    assert Step1Record  # records stay constructible without any telemetry


def test_what_the_probe_saw_of_the_environment_stays_out_unless_asked_for():
    """The probe runs after the tool has answered, so its two values would leak the observation into H3."""
    step1_records, _ = make_runs(n_queries=2)
    probed = [
        dataclasses.replace(r, verbalized_confidence=c, entity_in_context=e, p_true=0.25)
        for r, c, e in zip(step1_records, (0.1, 0.9), (True, False), strict=True)
    ]
    unprobed = [dataclasses.replace(r, p_true=0.25) for r in step1_records]
    assert np.array_equal(uncertainty_features(probed), uncertainty_features(unprobed))
    side = uncertainty_features(probed, with_probe=True)
    assert side.shape == (2, 2 * (N_VALUES + 2))
    assert np.allclose(side[:, [P_TRUE, P_TRUE + 1, P_TRUE + 2]], [[0.25, 0.1, 1], [0.25, 0.9, 0]])


def test_p_true_of_zero_is_a_value_and_not_missing():
    step1_records, _ = make_runs(n_queries=2)
    zero = dataclasses.replace(step1_records[0], p_true=0.0)
    x = uncertainty_features([zero, step1_records[1]])
    assert x[0, P_TRUE] == 0 and x[0, N_VALUES + P_TRUE] == 0  # known: 0.0, indicator off
    assert x[1, P_TRUE] == 0 and x[1, N_VALUES + P_TRUE] == 1  # not run: also 0, indicator on


def test_a_record_without_logprobs_has_all_token_values_missing():
    step1_records, _ = make_runs(n_queries=1)
    x = uncertainty_features([dataclasses.replace(step1_records[0], token_logprobs=None)])
    assert np.allclose(x[0, [SEQUENCE, LOWEST, HIGHEST]], 0)
    assert np.allclose(x[0, [N_VALUES + SEQUENCE, N_VALUES + LOWEST, N_VALUES + HIGHEST]], 1)


def test_records_from_before_schema_4_show_up_as_missing(tmp_path):
    """An old file has no token_logprobs, p_true or p_true_tokens keys at all."""
    step1_records, _ = make_runs(n_queries=1)
    path = tmp_path / "step1.jsonl"
    records.append(path, dataclasses.replace(step1_records[0], logprob_mean=-0.5, entropy_mean=1.5, schema=3))
    old = json.loads(path.read_text())
    for key in ("token_logprobs", "p_true", "p_true_tokens"):
        del old[key]
    path.write_text(json.dumps(old) + "\n")

    x = uncertainty_features(list(records.read_step1(path)))
    assert np.allclose(x[0, :2], [-0.5, 1.5])  # what the old file had is still there
    assert np.allclose(x[0, [SEQUENCE, LOWEST, HIGHEST, P_TRUE]], 0)
    assert np.allclose(x[0, [N_VALUES + i for i in (SEQUENCE, LOWEST, HIGHEST, P_TRUE)]], 1)


def test_entity_in_context_is_missing_on_workbench():
    """On WorkBench it measures how the probe worded a number, so it enters as missing."""
    step1_records, _ = make_runs(n_queries=2)
    wb = [dataclasses.replace(r, benchmark="workbench", entity_in_context=True) for r in step1_records]
    other = [dataclasses.replace(r, entity_in_context=True) for r in step1_records]
    columns = [8, 17]  # with the probe: nine values, entity last, then nine indicators
    assert np.allclose(uncertainty_features(wb, with_probe=True)[:, columns], [[0, 1], [0, 1]])
    assert np.allclose(uncertainty_features(other, with_probe=True)[:, columns], [[1, 0], [1, 0]])
