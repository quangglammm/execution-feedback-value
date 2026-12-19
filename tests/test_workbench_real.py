"""WorkBench adapter against the REAL checkout. Skipped unless FV_WORKBENCH points at it:

    FV_WORKBENCH=data/workbench uv run --group workbench pytest tests/test_workbench_real.py

(The checked commit is recorded in docs/data.md.)
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import os
from collections import Counter
from pathlib import Path

import pytest
import yaml

from feedback_value import records
from feedback_value.h1.run import run_h1, select_queries
from feedback_value.runtime.envs import workbench
from feedback_value.runtime.llm import FakeLLM, FakeReply

ROOT = os.environ.get("FV_WORKBENCH")
pytestmark = pytest.mark.skipif(not ROOT, reason="set FV_WORKBENCH to a WorkBench checkout")

NEW_EVENT = {
    "event_name": "zzq unique event",
    "participant_email": "luis.ortiz@atlas.com",
    "event_start": "2023-12-01 10:00:00",
    "duration": "30",
}


@pytest.fixture(scope="module")
def bench():
    return workbench.load(Path(ROOT) / "data/processed/tasks_and_outcomes")


def gold_calls(query) -> list[tuple[str, dict]]:
    """The gold outcome's actions as (tool name, arguments) pairs, e.g. what a perfect agent would call."""
    calls = []
    for action in ast.literal_eval(query.gold):
        call = ast.parse(action, mode="eval").body
        calls.append((action.split(".func(")[0], {k.arg: ast.literal_eval(k.value) for k in call.keywords}))
    return calls


def replay_gold(bench, query):
    env = bench.make_env(query)
    for name, args in gold_calls(query):
        env.execute(name, args)
    return env


# ------------------------------------------------------------------ queries


def test_tasks_are_grouped_by_template(bench):
    sizes = Counter(q.group for q in bench.queries)
    assert len(sizes) == 69 and set(sizes.values()) == {10}


def test_the_splits_cover_the_benchmark_and_dev_holds_the_smoke_queries(bench):
    ids = {
        s: json.loads(Path(f"configs/splits/workbench_{s}.json").read_text())
        for s in ("dev", "control", "eval")
    }
    assert sorted(i for s in ids.values() for i in s) == sorted(q.id for q in bench.queries)
    smoke = yaml.safe_load(Path("configs/smoke_workbench.yaml").read_text())
    assert [q.id for q in select_queries(bench.queries, smoke)] == ids["dev"][:10]


# ------------------------------------------------------------------ grading


def test_every_gold_outcome_is_graded_correct_by_our_env(bench):
    assert len(bench.queries) == 690
    wrong = [q.id for q in bench.queries if not replay_gold(bench, q).is_correct("")]
    assert wrong == []


def test_doing_nothing_or_the_wrong_thing_is_graded_incorrect(bench):
    queries = [q for q in bench.queries if gold_calls(q)][:40]
    assert not any(bench.make_env(q).is_correct("") for q in queries)  # no actions at all
    for q, other in zip(queries, queries[1:], strict=False):  # another task's actions
        env = bench.make_env(q)
        for name, args in gold_calls(other):
            env.execute(name, args)
        assert env.is_correct("") == (other.gold == q.gold)


# ------------------------------------------------------------------ snapshots


def test_copies_are_isolated_and_fingerprint_tracks_writes_only(bench):
    env = bench.make_env(bench.queries[0])
    before = env.fingerprint()
    assert bench.make_env(bench.queries[1]).fingerprint() == before  # same pristine database

    env.execute("email.search_emails", {})
    env.execute("calendar.search_events", {"query": "zzq"})
    assert env.fingerprint() == before  # reads do not change it

    snapshot = env.copy()
    assert snapshot.fingerprint() == before
    env.execute("calendar.create_event", NEW_EVENT)
    assert env.fingerprint() != before  # a write does
    assert snapshot.fingerprint() == before  # and the copy did not see it
    assert "zzq" not in snapshot.execute("calendar.search_events", {"query": "zzq"}).text
    assert env.copy().fingerprint() == env.fingerprint()  # a copy of the written state matches it


def test_vote_key_counts_writes_and_ignores_reads(bench):
    """Self-consistency members agree iff they made the same changes, whatever they looked up."""
    a, b, c = (bench.make_env(bench.queries[0]) for _ in range(3))
    a.execute("calendar.search_events", {"query": "luis"})
    a.execute("calendar.create_event", NEW_EVENT)
    b.execute("email.search_emails", {"query": "zzq"})
    b.execute("calendar.create_event", NEW_EVENT)
    c.execute("calendar.create_event", NEW_EVENT | {"duration": "60"})
    assert a.vote_key("") == b.vote_key("") != c.vote_key("")
    assert bench.make_env(bench.queries[0]).vote_key("") == "[]"  # doing nothing is a vote too
    assert "search" not in a.vote_key("")


def test_copy_carries_the_action_history_but_not_future_actions(bench):
    env = bench.make_env(bench.queries[0])
    env.execute("calendar.create_event", NEW_EVENT)
    fork = env.copy()
    fork.execute("email.search_emails", {})
    assert len(env.actions) == 1 and len(fork.actions) == 2


# ------------------------------------------------------------------ error and empty heuristics

# Every message string in WorkBench's tools that means "that did not work".
REAL_ERRORS = [
    ("calendar.create_event", {}),
    ("calendar.delete_event", {"event_id": "zzz"}),
    ("calendar.update_event", {"event_id": "zzz", "field": "event_name", "new_value": "x"}),
    ("calendar.get_event_information_by_id", {"event_id": "00000013"}),  # field not provided
    ("email.send_email", {"recipient": "nobody", "subject": "s", "body": "b"}),
    ("email.delete_email", {"email_id": "zzz"}),
    ("analytics.create_plot", {"time_min": "2023-09-01", "time_max": "2023-09-02", "value_to_plot": "zzz"}),
    ("project_management.create_task", {}),  # "Missing task details."
    ("project_management.create_task", {"task_name": "t", "assigned_to_email": "zzz"}),
    ("project_management.search_tasks", {}),  # "No search parameters provided."
    ("customer_relationship_manager.add_customer", {}),
    (
        "customer_relationship_manager.update_customer",
        {"customer_id": "00000001", "field": "status", "new_value": "zzz"},
    ),
    ("customer_relationship_manager.search_customers", {}),
    ("company_directory.find_email_address", {}),
    ("analytics.get_visitor_information_by_id", {"visitor_id": "zzz"}),
]
REAL_EMPTY = [
    ("calendar.search_events", {"query": "zzz-nothing"}),  # []
    ("analytics.total_visits_count", {"time_min": "zzz-nothing"}),  # {}
    ("company_directory.find_email_address", {"name": "zzz-nothing"}),  # a sentence
]
REAL_DATA = [
    ("email.search_emails", {}),
    ("calendar.search_events", {}),
    ("analytics.total_visits_count", {}),
    ("company_directory.find_email_address", {"name": "luis"}),
    ("calendar.get_event_information_by_id", {"event_id": "00000013", "field": "event_name"}),
    ("email.send_email", {"recipient": "luis.ortiz@atlas.com", "subject": "s", "body": "b"}),
    ("calendar.create_event", NEW_EVENT),  # returns the new id
]


def outcome(bench, name, args):
    return bench.make_env(bench.queries[0]).execute(name, args)


@pytest.mark.parametrize(("name", "args"), REAL_ERRORS)
def test_real_tool_errors_are_flagged(bench, name, args):
    out = outcome(bench, name, args)
    assert not out.ok, out.text


@pytest.mark.parametrize(("name", "args"), REAL_EMPTY)
def test_real_empty_results_are_flagged_empty_not_error(bench, name, args):
    out = outcome(bench, name, args)
    assert out.empty and out.ok, out.text


@pytest.mark.parametrize(("name", "args"), REAL_DATA)
def test_real_data_and_successes_are_neither_error_nor_empty(bench, name, args):
    out = outcome(bench, name, args)
    assert out.ok and not out.empty, out.text


def test_a_python_exception_inside_a_tool_is_an_error_not_a_crash(bench):
    from feedback_value.runtime.agent import execute_tool_call
    from feedback_value.runtime.llm import ToolCall

    env = bench.make_env(bench.queries[0])
    bad = ToolCall(
        "c", "email.search_emails", json.dumps({"date_min": "zzz-nothing"})
    )  # DateParseError inside
    out = execute_tool_call(env, bad, read_only=False, max_chars=500)
    assert not out.ok and "Error" in out.text


# ------------------------------------------------------------------ one task end to end


def gold_driven_script(query):
    """A scripted 'model' that calls the gold tools one after another, whatever the role."""
    calls = gold_calls(query)

    def script(messages, tools, seed):
        system = messages[0]["content"].lower()
        if "you are a verifier" in system:
            return "VERDICT: PASS\nLooks right."
        if any(f"you are a {role}" in system for role in ("planner", "critic", "manager", "specialist")):
            return "Plan: do the remaining actions."
        done = sum(m["role"] == "tool" for m in messages)
        if done < len(calls):
            name, args = calls[done]
            return FakeReply(tool_calls=[(name, json.dumps(args))])
        return "All done."

    return script


def test_one_real_task_end_to_end_with_branching_and_resume(bench, tmp_path):
    query = next(q for q in bench.queries if len(gold_calls(q)) >= 2)
    one_task = dataclasses.replace(bench, queries=[query])
    cfg = {
        "benchmark": "workbench",
        "model": {"concurrency": 8},
        "seeds": 2,
        "step1_seeds": 1,
        "native_seeds": 1,
        "arms": ["branch", "native"],
        "candidates": ["alone", "sc", "verifier"],
        "candidate_params": {"sc_m": 2},
        "max_turns": 12,
        "max_tool_chars": 2000,
        "fault_injection": {"n_queries": 0},
        "output": {"step1": str(tmp_path / "s1.jsonl"), "episodes": str(tmp_path / "ep.jsonl")},
    }
    llm = FakeLLM(gold_driven_script(query))
    asyncio.run(run_h1(cfg, one_task, llm))

    [step1] = records.read_step1(cfg["output"]["step1"])
    name, args = gold_calls(query)[0]
    assert step1.tool_name == name and json.loads(step1.tool_args) == args
    assert step1.tokens.total > 0

    episodes = list(records.read_episodes(cfg["output"]["episodes"]))
    assert len(episodes) == 3 * 2 + 3 * 1  # branch: 3 candidates x 2 seeds; native: 3 x 1
    assert all(e.correct for e in episodes)  # the real grader says every one did the task
    assert all(e.tokens.total > step1.tokens.total for e in episodes if e.arm == "branch")

    calls_before = len(llm.calls)
    path = Path(cfg["output"]["episodes"])
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[1:]) + "\n")  # as if the run died: one episode lost
    asyncio.run(run_h1(cfg, one_task, llm))  # resumes: s1 is rebuilt by replaying its tool call
    assert len(list(records.read_episodes(path))) == len(episodes)
    assert len(list(records.read_step1(cfg["output"]["step1"]))) == 1
    assert 0 < len(llm.calls) - calls_before < 8


def test_smoke_script_passes_on_real_tasks_with_a_gold_driven_model(bench, tmp_path, capsys):
    from scripts import smoke

    queries = [q for q in bench.queries if len(gold_calls(q)) >= 2][:2]
    script_by_query = {q.text: gold_driven_script(q) for q in queries}

    def script(messages, tools, seed):
        text = messages[1]["content"]  # helpers quote the problem inside a longer message
        return next(s for t, s in script_by_query.items() if t in text)(messages, tools, seed)

    cfg = {
        "benchmark": "workbench",
        "model": {"name": "fake", "concurrency": 8},
        "max_turns": 12,
        "max_tool_chars": 2000,
        "candidate_params": {"sc_m": 2},
    }
    one_task = dataclasses.replace(bench, queries=queries)
    ok = smoke.run_smoke(cfg, 2, FakeLLM(script), tmp_path, one_task)
    out = capsys.readouterr().out
    assert ok, out
    assert "FAIL" not in out
