"""Soft step-1 telemetry: hedges, entity check, probe parsing, probe and P(True) isolation, schema."""

from __future__ import annotations

import asyncio
import json
import math

import pytest

from feedback_value import records
from feedback_value.runtime.agent import run_step1
from feedback_value.runtime.envs.base import Query
from feedback_value.runtime.llm import FakeLLM, FakeReply, ToolCall
from feedback_value.runtime.telemetry import (
    P_TRUE_PROMPT,
    P_TRUE_SEED_OFFSET,
    PROBE_PROMPT,
    PROBE_SEED_OFFSET,
    action_text,
    count_hedges,
    entity_in_context,
    p_true_from,
    parse_probe,
)
from tests.fakes import FakeEnv, call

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


def lp(*alternatives: tuple[str, float]) -> list[list]:
    """One generated token whose sampled token is the first alternative."""
    token, probability = alternatives[0]
    return [[token, math.log(probability), [[t, math.log(p)] for t, p in alternatives]]]


STEP1_LOGPROBS = [["read", math.log(0.9), [["read", math.log(0.9)], ["write", math.log(0.1)]]]]
P_TRUE_LOGPROBS = lp(("True", 0.6), (" true", 0.1), ("False", 0.3))  # P(True) = (0.6 + 0.1) / (0.7 + 0.3)
THOUGHT = "I think the key is there, maybe."


def script(messages, tools, seed):
    if messages[-1]["content"] == PROBE_PROMPT:
        return "ENTITY: 1\nCONFIDENCE: 60"
    if messages[-1]["content"] == P_TRUE_PROMPT:
        return FakeReply("True", token_logprobs=P_TRUE_LOGPROBS)
    return FakeReply(THOUGHT, [("read", json.dumps({"key": "a"}))], token_logprobs=STEP1_LOGPROBS)


def test_side_calls_do_not_change_s1_or_step1_tokens():
    with_side_calls, without = FakeLLM(script), FakeLLM(script)
    record_p, state_p = step1(with_side_calls)
    record_n, state_n = step1(without, probe=False)
    assert state_p.messages == state_n.messages  # s1 identical
    assert record_p.tokens == record_n.tokens  # side-call costs are not in step-1 tokens
    assert record_p.token_logprobs == record_n.token_logprobs == STEP1_LOGPROBS
    for side_call_prompt in (PROBE_PROMPT, P_TRUE_PROMPT):
        assert side_call_prompt not in json.dumps(state_p.messages)
    assert len(with_side_calls.calls) == 3 and len(without.calls) == 1


def test_the_probe_request_is_still_the_whole_step1_chat_plus_the_probe_question():
    llm = FakeLLM(script)
    _, state = step1(llm)
    assert llm.calls[1] == (
        state.messages + [{"role": "user", "content": PROBE_PROMPT}],
        3 + PROBE_SEED_OFFSET,
    )


def test_probe_fills_telemetry_and_is_charged_separately():
    llm = FakeLLM(script)
    record, _ = step1(llm)
    assert record.verbalized_confidence == 0.6
    assert record.hop1_entity == "1" and record.entity_in_context is True  # observation is "1"
    assert record.hedge_count == 2
    assert record.probe_tokens == llm.usage[1] and record.probe_tokens.total > 0
    assert llm.calls[1][1] == 3 + PROBE_SEED_OFFSET
    assert record.tokens == llm.usage[0]


def test_probe_off_leaves_probe_and_p_true_fields_empty():
    record, _ = step1(FakeLLM(script), probe=False)
    assert record.probe_tokens is None and record.verbalized_confidence is None
    assert record.hop1_entity is None and record.entity_in_context is None
    assert record.p_true is None and record.p_true_tokens is None
    assert record.hedge_count == 2  # hedging needs no probe
    assert record.token_logprobs == STEP1_LOGPROBS  # the step-1 logprobs are not a side call


def test_probe_garbage_gives_missing_not_a_crash():
    record, _ = step1(FakeLLM(lambda m, t, s: call("read", key="a")))
    assert record.hop1_entity is None and record.verbalized_confidence is None
    assert record.probe_tokens is not None


# ---------------------------------------------------------------- P(True)


def test_p_true_known_answer_sums_variants_and_counts_the_sampled_token_once():
    # True = " True" 0.5 (the sampled token, also an alternative) + "true" 0.125; False = 0.25 + 0.0625
    rows = lp((" True", 0.5), ("true", 0.125), ("False", 0.25), (" FALSE", 0.0625), ("Maybe", 0.0625))
    assert p_true_from(rows) == pytest.approx(0.625 / 0.9375)
    assert p_true_from(lp(("True", 0.3), ("False", 0.2))) == pytest.approx(0.6)  # not 0.6 / 0.8


def test_p_true_adds_the_sampled_token_when_it_is_not_among_the_alternatives():
    sampled = [["TRUE", math.log(0.25), [["True", math.log(0.5)], ["False", math.log(0.25)]]]]
    assert p_true_from(sampled) == pytest.approx(0.75 / 1.0)  # True 0.5 + TRUE 0.25, False 0.25


def test_p_true_looks_only_at_the_first_generated_token():
    assert p_true_from(
        lp(("True", 0.9), ("False", 0.1)) + lp(("False", 0.99), ("True", 0.01))
    ) == pytest.approx(0.9)


def test_p_true_is_missing_not_half_when_there_is_nothing_to_compare():
    assert p_true_from(None) is None and p_true_from([]) is None
    assert p_true_from(lp(("Maybe", 0.6), ("Yes", 0.3))) is None  # neither word
    assert p_true_from([["True", -0.1, []]]) == 1.0  # the sampled token alone, no alternatives
    assert p_true_from(lp(("False", 0.9))) == 0.0


def test_the_action_is_written_out_as_plain_text():
    call = ToolCall("c1", "read", '{"key": "a"}')
    assert action_text("Let me look.", call) == 'Let me look.\n\nTool call: read({"key": "a"})'
    assert action_text("Just an answer.", None) == "Just an answer."
    assert action_text("  ", call) == 'Tool call: read({"key": "a"})'
    assert action_text("", None) == "(no thought and no tool call)"


def test_p_true_sees_the_action_but_never_the_observation():
    secret = "ZEBRA-OBSERVATION-4417"
    tools_seen = []

    def recording_script(messages, tools, seed):
        tools_seen.append(tools)
        return script(messages, tools, seed)

    llm = FakeLLM(recording_script)
    record, state = asyncio.run(
        run_step1(QUERY, FakeEnv({"a": secret}), llm, 3, benchmark="fake", max_tool_chars=2000)
    )
    assert record.observation == secret and secret in json.dumps(state.messages)  # step 1 did see it
    asked, seed = llm.calls[2]
    assert secret not in json.dumps(asked) and seed == 3 + P_TRUE_SEED_OFFSET
    assert asked == [
        state.messages[0],  # the same system prompt and question as step 1 was given
        state.messages[1],
        {"role": "assistant", "content": f'{THOUGHT}\n\nTool call: read({{"key": "a"}})'},
        {"role": "user", "content": P_TRUE_PROMPT},
    ]
    assert tools_seen[2] is None and llm.asked_max_tokens[2] == 1 and llm.asked_logprobs[2]


def test_p_true_judges_a_step_that_called_no_tool():
    llm = FakeLLM(lambda m, t, s: script(m, t, s) if m[-1]["content"] == P_TRUE_PROMPT else "I know it.")
    record, _ = step1(llm)
    assert record.tool_name is None and record.p_true == pytest.approx(0.7)
    assert llm.calls[2][0][2] == {"role": "assistant", "content": "I know it."}


def test_p_true_is_filled_and_charged_apart_from_everything_else():
    llm = FakeLLM(script)
    record, _ = step1(llm)
    assert record.p_true == pytest.approx(0.7)
    assert record.p_true_tokens == llm.usage[2] and record.p_true_tokens.total > 0
    assert record.tokens == llm.usage[0] and record.probe_tokens == llm.usage[1]  # neither holds its cost
    assert (
        P_TRUE_SEED_OFFSET >= 2 * PROBE_SEED_OFFSET
    )  # seeds below 1e6 never make the two sets of seeds meet


def test_p_true_missing_when_the_server_gave_no_logprobs():
    record, _ = step1(FakeLLM(lambda m, t, s: call("read", key="a")))
    assert record.p_true is None and record.p_true_tokens is not None and record.token_logprobs is None


# ---------------------------------------------------------------- records


def test_current_schema_round_trip(tmp_path):
    record, _ = step1(FakeLLM(script))
    path = tmp_path / "s1.jsonl"
    records.append(path, record)
    (back,) = records.read_step1(path)
    assert back == record and back.schema == records.SCHEMA == 4
    assert back.token_logprobs == STEP1_LOGPROBS and back.p_true == pytest.approx(0.7)
    assert back.p_true_tokens == record.p_true_tokens != record.probe_tokens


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
    assert rec.token_logprobs is None and rec.p_true is None and rec.p_true_tokens is None


def test_schema3_line_still_reads(tmp_path):
    line = {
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
        "probe_tokens": {"input": 9, "cached": 0, "output": 3, "thinking": 0, "total": 12},
        "group": "g",
        "schema": 3,
    }
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(line) + "\n")
    (rec,) = records.read_step1(path)
    assert rec.probe_tokens == records.Tokens(9, 0, 3, 0) and rec.group == "g"
    assert rec.token_logprobs is None and rec.p_true is None and rec.p_true_tokens is None
