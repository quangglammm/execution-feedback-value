"""Positive control: the injected fault replaces the observation and the call is not executed."""

from __future__ import annotations

import asyncio

from feedback_value.runtime.agent import rebuild_state, run_step1
from feedback_value.runtime.envs.base import Query
from feedback_value.runtime.faults import FAULT_MESSAGE, pick_fault_queries
from feedback_value.runtime.llm import FakeLLM
from tests.fakes import FakeEnv, call

QUERY = Query("q0", "Write done=yes.", "yes")


def faulted_step1():
    llm = FakeLLM(lambda m, t, s: call("write", key="done", value="yes"))
    return asyncio.run(
        run_step1(QUERY, FakeEnv(), llm, 0, benchmark="fake", max_tool_chars=2000, inject_fault=True)
    )


def test_fault_replaces_observation_and_skips_execution():
    record, state = faulted_step1()
    assert record.observation == FAULT_MESSAGE
    assert state.messages[-1] == {"role": "tool", "tool_call_id": "call_step1", "content": FAULT_MESSAGE}
    assert state.env.db == {"a": "1"} and state.env.writes == []  # the write never ran
    assert record.fault_injected and record.flags["tool_error"]
    assert record.flags["state_changed"] is False


def test_faulted_state_rebuilds_without_executing_the_call():
    record, _ = faulted_step1()
    rebuilt = rebuild_state(QUERY, FakeEnv(), record, max_tool_chars=2000)
    assert rebuilt.env.writes == [] and rebuilt.messages[-1]["content"] == FAULT_MESSAGE


def test_fault_queries_are_a_stable_random_fraction_of_the_first_n():
    ids = [f"q{i}" for i in range(300)]
    picked = pick_fault_queries(ids, n_queries=100, fraction=0.5)
    assert len(picked) == 50 and picked <= set(ids[:100])
    assert picked == pick_fault_queries(ids, 100, 0.5)
    assert pick_fault_queries(ids, 0, 0.5) == set()
