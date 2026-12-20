"""Token ledger, step-1 accounting, and snapshot isolation."""

from __future__ import annotations

import asyncio

from feedback_value.records import Tokens
from feedback_value.runtime.agent import Ledger, new_state, rebuild_state, run_agent, run_step1
from feedback_value.runtime.continuations import Params, run_episode
from feedback_value.runtime.envs.base import Query
from feedback_value.runtime.llm import FakeLLM, FakeReply
from tests.fakes import FakeEnv, call, fake_llm

QUERY = Query("q0", "Write done=yes.", "yes")
PARAMS = Params()


def step1(llm, **kw):
    return asyncio.run(run_step1(QUERY, FakeEnv(), llm, 0, benchmark="fake", max_tool_chars=2000, **kw))


def test_ledger_sums_every_call_and_total_is_input_plus_output():
    def scripted(messages, tools, seed):
        if messages[-1]["role"] == "tool":
            return FakeReply("done", cached=4, thinking=6)
        return FakeReply(tool_calls=[("read", '{"key": "a"}')], cached=2, thinking=3)

    llm, ledger, env = FakeLLM(scripted), Ledger(), FakeEnv()
    state = new_state(QUERY, env)
    asyncio.run(run_agent(llm, ledger, state.messages, env, seed=0, max_turns=5, max_tool_chars=100))
    expected = sum(llm.usage, Tokens())
    assert len(llm.usage) == 2 and ledger.n_calls == 2
    assert ledger.tokens == expected
    assert ledger.tokens.cached == 6 and ledger.tokens.thinking == 9
    assert ledger.tokens.total == ledger.tokens.input + ledger.tokens.output
    assert ledger.tokens.output >= ledger.tokens.thinking  # thinking is a part of output


def test_truncated_calls_are_counted():
    llm = FakeLLM(lambda m, t, s: FakeReply("cut off", finish_reason="length"))
    env = FakeEnv()
    ledger = Ledger()
    asyncio.run(
        run_agent(llm, ledger, new_state(QUERY, env).messages, env, seed=0, max_turns=3, max_tool_chars=10)
    )
    assert ledger.truncated_calls == 1


def test_branched_episode_includes_step1_tokens():
    llm = fake_llm()
    record, s1 = step1(llm)
    n_step1_calls = len(llm.usage)  # step 1 plus its two side calls, the probe and P(True)
    episode = asyncio.run(
        run_episode("alone", s1, llm, 0, PARAMS, query=QUERY, benchmark="fake", step1=record)
    )
    continuation = sum(llm.usage[n_step1_calls:], Tokens())
    assert record.tokens == llm.usage[0]
    assert record.probe_tokens == llm.usage[1]  # the side calls are charged on the record, not the episode
    assert record.p_true_tokens == llm.usage[2]
    assert episode.tokens == record.tokens + continuation
    assert episode.tokens.total == episode.tokens.input + episode.tokens.output
    assert episode.n_calls == len(llm.usage) - 2  # all but the probe and P(True)
    # one output length per call, step 1 first, for setting the max_tokens guard
    assert episode.call_output_tokens == [llm.usage[0].output] + [u.output for u in llm.usage[3:]]
    assert episode.arm == "branch" and episode.step1_seed == 0


def test_native_episode_has_no_step1_tokens():
    llm = fake_llm()
    episode = asyncio.run(
        run_episode(
            "alone", new_state(QUERY, FakeEnv()), llm, 0, PARAMS, query=QUERY, benchmark="fake", step1=None
        )
    )
    assert episode.tokens == sum(llm.usage, Tokens())
    assert episode.arm == "native" and episode.step1_seed is None and episode.correct


def test_step1_record_and_flags():
    record, state = step1(fake_llm())
    assert (record.tool_name, record.observation) == ("read", "1")
    assert record.flags == {"tool_error": False, "state_changed": False, "empty_result": False}

    def writes_first(messages, tools, seed):
        return call("write", key="x", value="1")

    record, _ = step1(FakeLLM(writes_first))
    assert record.flags["state_changed"] is True

    record, _ = step1(FakeLLM(lambda m, t, s: call("read", key="missing")))
    assert record.flags["tool_error"] is True

    record, _ = step1(FakeLLM(lambda m, t, s: call("read", key="none")))
    assert record.flags["empty_result"] is True


def test_step1_answering_without_a_tool_call():
    record, state = step1(FakeLLM(lambda m, t, s: "I know it already."))
    assert record.tool_name is None and record.observation is None and state.finished


def test_step1_keeps_only_the_first_tool_call():
    two_calls = FakeReply(tool_calls=[("read", '{"key": "a"}'), ("write", '{"key": "z", "value": "1"}')])
    record, state = step1(FakeLLM(lambda m, t, s: two_calls))
    assert record.tool_name == "read" and "z" not in state.env.db
    assert len(state.messages[2]["tool_calls"]) == 1


def test_continuation_does_not_touch_the_snapshot_or_its_siblings():
    llm = fake_llm()
    record, s1 = step1(llm)
    before_messages = [dict(m) for m in s1.messages]

    first = s1.copy()
    second = s1.copy()
    first.env.execute("write", {"key": "a", "value": "changed"})
    first.messages.append({"role": "user", "content": "extra"})
    assert second.env.db == {"a": "1"} and s1.env.db == {"a": "1"}
    assert s1.messages == before_messages and len(second.messages) == len(before_messages)

    # a whole episode that writes to its environment leaves s1 alone too
    episode = asyncio.run(
        run_episode("alone", s1, llm, 0, PARAMS, query=QUERY, benchmark="fake", step1=record)
    )
    assert episode.correct
    assert s1.env.db == {"a": "1"} and s1.messages == before_messages


def test_rebuilt_state_matches_the_original():
    record, s1 = step1(fake_llm())
    rebuilt = rebuild_state(QUERY, FakeEnv(), record, max_tool_chars=2000)
    assert rebuilt.messages == s1.messages and rebuilt.env.db == s1.env.db
