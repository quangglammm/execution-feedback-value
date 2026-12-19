"""Soft step-1 telemetry: hedges, entity check, probe parsing, probe isolation, schema, features."""

from __future__ import annotations

import asyncio
import dataclasses
import json

import numpy as np

from feedback_value import records
from feedback_value.analysis.features import uncertainty_features
from feedback_value.records import Step1Record, Tokens
from feedback_value.runtime.agent import run_step1
from feedback_value.runtime.envs.base import Query
from feedback_value.runtime.llm import FakeLLM, FakeReply
from feedback_value.runtime.telemetry import (
    PROBE_PROMPT,
    PROBE_SEED_OFFSET,
    count_hedges,
    entity_in_context,
    parse_probe,
)
from tests.fakes import FakeEnv, call
from tests.synthetic import make_runs

QUERY = Query("q0", "Write done=yes.", "yes")


def step1(llm, **kw):
    return asyncio.run(run_step1(QUERY, FakeEnv(), llm, 3, benchmark="fake", max_tool_chars=2000, **kw))


# ---------------------------------------------------------------- hedges


def test_hedge_count_and_rate_known_answer():
    count, rate = count_hedges("I think it might be here, maybe. Not  sure though.")  # 4 hedges, 10 words
    assert count == 4 and rate == 4 / 10


def test_hedges_are_whole_words_and_case_insensitive():
    assert count_hedges("It is UNLIKELY. Mighty.")[0] == 0
    assert count_hedges("PERHAPS so")[0] == 1
    assert count_hedges("") == (0, 0.0)


# ---------------------------------------------------------------- entity in context


def test_entity_check_ignores_case_whitespace_and_wrapping_punctuation():
    obs = "Paragraph 1: Barack  Obama was born in\nHonolulu, Hawaii."
    assert entity_in_context("barack obama", obs)
    assert entity_in_context('"Honolulu, Hawaii".', obs)
    assert entity_in_context("**Barack Obama**", obs)


def test_entity_check_is_verbatim_inside_and_none_when_unknown():
    obs = "Honolulu, Hawaii"
    assert entity_in_context("Honolulu Hawaii", obs) is False  # inner punctuation must match
    assert entity_in_context("Chicago", obs) is False
    assert entity_in_context(None, obs) is None
    assert entity_in_context("Honolulu", None) is None
    assert entity_in_context("...", obs) is None


# ---------------------------------------------------------------- probe parser


def test_parse_probe_clean_and_messy():
    assert parse_probe("ENTITY: Honolulu\nCONFIDENCE: 85") == ("Honolulu", 0.85)
    assert parse_probe('**ENTITY:** "Honolulu"\n**CONFIDENCE:** 70%') == ("Honolulu", 0.70)
    assert parse_probe("Sure!\nentity : Pat O'Neil Jr.\nconfidence: 0.8") == ("Pat O'Neil Jr.", 0.8)
    assert parse_probe("ENTITY: NONE.\nCONFIDENCE: 100") == (None, 1.0)


def test_parse_probe_missing_or_garbage_is_none():
    assert parse_probe("I cannot say.") == (None, None)
    assert parse_probe("ENTITY:\nCONFIDENCE: high") == (None, None)
    assert parse_probe("CONFIDENCE: 250") == (None, None)


# ---------------------------------------------------------------- the probe is a side call


def script(messages, tools, seed):
    if messages[-1]["content"] == PROBE_PROMPT:
        return "ENTITY: 1\nCONFIDENCE: 60"
    return FakeReply("I think the key is there, maybe.", [("read", json.dumps({"key": "a"}))])


def test_probe_does_not_change_s1_or_step1_tokens():
    with_probe, without = FakeLLM(script), FakeLLM(script)
    record_p, state_p = step1(with_probe)
    record_n, state_n = step1(without, probe=False)
    assert state_p.messages == state_n.messages  # s1 identical
    assert record_p.tokens == record_n.tokens  # probe cost is not in step-1 tokens
    assert PROBE_PROMPT not in json.dumps(state_p.messages)
    assert len(with_probe.calls) == 2 and len(without.calls) == 1


def test_probe_fills_telemetry_and_is_charged_separately():
    llm = FakeLLM(script)
    record, _ = step1(llm)
    assert record.verbalized_confidence == 0.6
    assert record.hop1_entity == "1" and record.entity_in_context is True  # observation is "1"
    assert record.hedge_count == 2
    assert record.probe_tokens == llm.usage[1] and record.probe_tokens.total > 0
    assert llm.calls[1][1] == 3 + PROBE_SEED_OFFSET
    assert record.tokens == llm.usage[0]


def test_probe_off_leaves_probe_fields_empty():
    record, _ = step1(FakeLLM(script), probe=False)
    assert record.probe_tokens is None and record.verbalized_confidence is None
    assert record.hop1_entity is None and record.entity_in_context is None
    assert record.hedge_count == 2  # hedging needs no probe


def test_probe_garbage_gives_missing_not_a_crash():
    record, _ = step1(FakeLLM(lambda m, t, s: call("read", key="a")))
    assert record.hop1_entity is None and record.verbalized_confidence is None
    assert record.probe_tokens is not None


# ---------------------------------------------------------------- records


def test_current_schema_round_trip(tmp_path):
    record, _ = step1(FakeLLM(script))
    path = tmp_path / "s1.jsonl"
    records.append(path, record)
    (back,) = records.read_step1(path)
    assert back == record and back.schema == records.SCHEMA == 3


def test_schema1_line_still_reads(tmp_path):
    old = {
        "benchmark": "b",
        "query_id": "q",
        "query": "?",
        "step1_seed": 0,
        "thought": "t",
        "tool_name": None,
        "tool_args": None,
        "observation": None,
        "flags": {},
        "tokens": {"input": 5, "cached": 0, "output": 2, "thinking": 0, "total": 7},
        "fault_injected": False,
        "logprob_mean": -0.5,
        "entropy_mean": None,
        "schema": 1,
    }
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(old) + "\n")
    (rec,) = records.read_step1(path)
    assert rec.schema == 1 and rec.logprob_mean == -0.5
    assert rec.probe_tokens is None and rec.hedge_rate is None and rec.entity_in_context is None
    assert rec.group is None


# ---------------------------------------------------------------- features


def test_uncertainty_block_shape_values_and_missing_indicators():
    step1_records, _ = make_runs(n_queries=3)
    full = dataclasses.replace(
        step1_records[0],
        logprob_mean=-0.5,
        entropy_mean=1.5,
        verbalized_confidence=0.7,
        hedge_rate=0.1,
        entity_in_context=True,
        probe_tokens=Tokens(10, 0, 5),
    )
    partial = dataclasses.replace(step1_records[1], logprob_mean=-1.0, entity_in_context=False)
    x = uncertainty_features([full, partial, step1_records[2]])
    assert x.shape == (3, 10)
    assert np.allclose(x[0], [-0.5, 1.5, 0.7, 0.1, 1, 0, 0, 0, 0, 0])
    assert np.allclose(x[1], [-1.0, 0, 0, 0, 0, 0, 1, 1, 1, 0])
    assert np.allclose(x[2], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    assert Step1Record  # records stay constructible without any telemetry


def test_entity_in_context_is_missing_on_workbench():
    """On WorkBench it measures how the probe worded a number, so it enters as missing."""
    step1_records, _ = make_runs(n_queries=2)
    wb = [dataclasses.replace(r, benchmark="workbench", entity_in_context=True) for r in step1_records]
    other = [dataclasses.replace(r, entity_in_context=True) for r in step1_records]
    assert np.allclose(uncertainty_features(wb)[:, [4, 9]], [[0, 1], [0, 1]])  # value 0, missing 1
    assert np.allclose(uncertainty_features(other)[:, [4, 9]], [[1, 0], [1, 0]])
