"""All eight candidates end to end on the fake world, and the resumable runner."""

from __future__ import annotations

import asyncio
import json

import pytest

from feedback_value import records
from feedback_value.h1.run import run_h1
from feedback_value.records import CANDIDATES
from feedback_value.runtime.agent import new_state, run_step1
from feedback_value.runtime.continuations import Params, run_episode
from feedback_value.runtime.envs.base import Query
from feedback_value.runtime.prompts import (
    QA_ANSWER_FORMAT,
    READ_ONLY_NOTE,
    acting_note,
    read_only_note,
    system_prompt,
)
from tests.fakes import FakeEnv, fake_benchmark, fake_llm

QUERY = Query("q0", "Write done=yes.", "yes")


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_candidate_runs_from_the_shared_step1(candidate):
    llm = fake_llm()
    step1, s1 = asyncio.run(run_step1(QUERY, FakeEnv(), llm, 0, benchmark="fake", max_tool_chars=2000))
    ep = asyncio.run(run_episode(candidate, s1, llm, 1, Params(), query=QUERY, benchmark="fake", step1=step1))
    assert ep.correct and ep.candidate == candidate and ep.arm == "branch"
    assert ep.tokens.total > step1.tokens.total and ep.n_calls >= 2
    if candidate == "sc":  # every member wrote done=yes, so all three agree and member 0 wins
        assert ep.extra == {"n_forks": 3, "sc_vote_keys": ['[["done", "yes"]]'] * 3, "sc_winner": 0}
    else:
        assert ep.extra == {"n_forks": 1}


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_candidate_runs_from_scratch(candidate):
    ep = asyncio.run(
        run_episode(
            candidate,
            new_state(QUERY, FakeEnv()),
            fake_llm(),
            0,
            Params(),
            query=QUERY,
            benchmark="fake",
            step1=None,
        )
    )
    assert ep.correct and ep.arm == "native" and ep.tokens.total > 0


def test_a_finished_step1_makes_alone_free():
    llm = fake_llm()
    llm.script = lambda m, t, s: "No tool needed."
    step1, s1 = asyncio.run(run_step1(QUERY, FakeEnv(), llm, 0, benchmark="fake", max_tool_chars=2000))
    ep = asyncio.run(run_episode("alone", s1, llm, 0, Params(), query=QUERY, benchmark="fake", step1=step1))
    assert ep.tokens == step1.tokens and ep.n_calls == 1


def config(tmp_path, **overrides):
    cfg = {
        "benchmark": "fake",
        "model": {"concurrency": 16},
        "seeds": 2,
        "step1_seeds": 1,
        "native_seeds": 1,
        "arms": ["branch", "native"],
        "candidates": ["alone", "planner_executor"],
        "fault_injection": {"n_queries": 0},
        "output": {"step1": str(tmp_path / "s1.jsonl"), "episodes": str(tmp_path / "ep.jsonl")},
    }
    return cfg | overrides


def test_run_writes_every_cell_and_resume_skips_done_work(tmp_path):
    cfg, bench, llm = config(tmp_path), fake_benchmark(2), fake_llm()
    asyncio.run(run_h1(cfg, bench, llm))

    episodes = list(records.read_episodes(cfg["output"]["episodes"]))
    assert len(episodes) == 2 * (
        2 * 2 + 2 * 1
    )  # per query: branch 2 cands x 2 seeds + native 2 cands x 1 seed
    assert len(list(records.read_step1(cfg["output"]["step1"]))) == 2

    calls_after_full_run = len(llm.calls)
    asyncio.run(run_h1(cfg, bench, llm))  # nothing left to do
    assert len(llm.calls) == calls_after_full_run

    # drop one branched episode (as if the run died) and resume: only that one is redone
    path = tmp_path / "ep.jsonl"
    lines = path.read_text().splitlines()
    dropped = next(
        i for i, line in enumerate(lines) if '"arm": "branch"' in line and '"candidate": "alone"' in line
    )
    path.write_text("\n".join(line for i, line in enumerate(lines) if i != dropped) + "\n")
    asyncio.run(run_h1(cfg, bench, llm))
    assert len(list(records.read_episodes(path))) == len(episodes)
    assert len(list(records.read_step1(cfg["output"]["step1"]))) == 2  # step 1 was rebuilt, not rerun
    redone_calls = len(llm.calls) - calls_after_full_run
    assert 0 < redone_calls < 4  # alone from a finished-or-not s1: a handful of calls, not a whole query


def test_the_querys_group_reaches_the_saved_step1(tmp_path):
    """Lose it and the bootstrap silently treats related queries as independent."""
    cfg = config(tmp_path, arms=["branch"], candidates=["alone"])
    bench = fake_benchmark(2)
    for q in bench.queries:
        q.group = "template 1"
    asyncio.run(run_h1(cfg, bench, fake_llm()))
    assert [r.group for r in records.read_step1(cfg["output"]["step1"])] == ["template 1"] * 2


def test_fault_injection_in_a_run(tmp_path):
    cfg = config(
        tmp_path, arms=["branch"], candidates=["alone"], fault_injection={"n_queries": 2, "fraction": 0.5}
    )
    asyncio.run(run_h1(cfg, fake_benchmark(2), fake_llm()))
    step1 = list(records.read_step1(cfg["output"]["step1"]))
    assert sorted(r.fault_injected for r in step1) == [False, True]
    episodes = {e.query_id: e for e in records.read_episodes(cfg["output"]["episodes"]) if e.seed == 0}
    for r in step1:
        assert episodes[r.query_id].fault_injected == r.fault_injected


def test_read_only_helpers_are_told_the_acting_agent_has_the_hidden_tools():
    """A read-only helper must not conclude a write tool does not exist (WorkBench smoke, 2026-12-18)."""
    llm = fake_llm()
    step1, s1 = asyncio.run(run_step1(QUERY, FakeEnv(), llm, 0, benchmark="fake", max_tool_chars=2000))
    asyncio.run(run_episode("verifier", s1, llm, 1, Params(), query=QUERY, benchmark="fake", step1=step1))
    systems = {messages[0]["content"] for messages, *_ in llm.calls}
    verifier = next(s for s in systems if "You are a verifier" in s)
    assert "hidden from you: write." in verifier
    solver = next(s for s in systems if "You are a verifier" not in s)
    assert "hidden from you" not in solver  # the acting agent is told nothing of the kind


def test_read_only_note_without_hidden_tools_is_the_plain_one():
    assert read_only_note([]) == READ_ONLY_NOTE
    assert "a.b, c.d" in read_only_note(["a.b", "c.d"])


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_agents_that_act_on_helpers_work_are_told_which_tools_only_they_have(candidate):
    """Acting agents believed helpers who said a write tool was unavailable (second smoke, 2026-12-18)."""
    llm = fake_llm()
    step1, s1 = asyncio.run(run_step1(QUERY, FakeEnv(), llm, 0, benchmark="fake", max_tool_chars=2000))
    asyncio.run(run_episode(candidate, s1, llm, 1, Params(), query=QUERY, benchmark="fake", step1=step1))
    note = acting_note(["write"])
    told = any(note in (m["content"] or "") for messages, _ in llm.calls for m in messages)
    # alone and sc have no helpers; the fake verifier always passes, so its solver gets no message
    assert told == (candidate not in {"alone", "sc", "verifier"})
    assert note not in json.dumps(s1.messages)  # the shared step 1 is untouched


@pytest.mark.parametrize("started", [True, False])
def test_the_verifier_never_sees_an_earlier_review(started):
    """A verifier shown its old "VERDICT: FAIL" judged that, not the work (MuSiQue smoke, 2026-12-18)."""
    llm = fake_llm()
    plain = llm.script
    review = "VERDICT: FAIL\nOLD COMPLAINT"
    llm.script = lambda m, t, s: review if "You are a verifier" in m[0]["content"] else plain(m, t, s)
    step1, start = None, new_state(QUERY, FakeEnv())
    if started:
        step1, start = asyncio.run(run_step1(QUERY, FakeEnv(), llm, 0, benchmark="fake", max_tool_chars=2000))
    asyncio.run(run_episode("verifier", start, llm, 1, Params(), query=QUERY, benchmark="fake", step1=step1))

    shown = [m[1]["content"] for m, _ in llm.calls if "You are a verifier" in m[0]["content"]]
    assert len(shown) == 2  # both rounds ran
    assert not any("OLD COMPLAINT" in s for s in shown)
    assert "[The agent was asked to continue]" in shown[1] and "Tool result: ok" in shown[1]
    # the solver still gets every review
    solver_chats = [m for m, _ in llm.calls if "You are a verifier" not in m[0]["content"]]
    assert sum("OLD COMPLAINT" in (m["content"] or "") for m in solver_chats[-1]) == 2


def test_every_role_that_answers_a_question_gets_the_same_answer_rule():
    def prompt(role, domain="qa"):
        return system_prompt(domain, "", role, read_only=False)

    for role in ("Solver", "Judge", "Synthesizer", "Debater"):
        assert prompt(role).count(QA_ANSWER_FORMAT) == 1
        assert QA_ANSWER_FORMAT not in prompt(role, "workbench")
    assert QA_ANSWER_FORMAT not in prompt("Verifier")


def test_no_acting_note_when_nothing_is_hidden():
    assert acting_note([]) == ""


def test_only_step1_and_p_true_ask_for_logprobs_and_only_p_true_for_its_own_limit():
    llm = fake_llm()
    step1, s1 = asyncio.run(run_step1(QUERY, FakeEnv(), llm, 0, benchmark="fake", max_tool_chars=2000))
    asyncio.run(run_episode("debate", s1, llm, 1, Params(), query=QUERY, benchmark="fake", step1=step1))
    # calls in order: step 1, the probe, P(True), then the continuation
    assert llm.asked_logprobs[:3] == [True, False, True] and len(llm.asked_logprobs) > 5
    assert not any(llm.asked_logprobs[3:])
    assert llm.asked_max_tokens[:3] == [None, None, 1] and not any(llm.asked_max_tokens[3:])


def test_transcripts_hold_every_agents_chat_once(tmp_path):
    path = tmp_path / "transcripts.jsonl"
    cfg = config(tmp_path, arms=["branch"], seeds=1, candidates=["critic", "sc"])
    cfg["output"]["transcripts"] = str(path)
    asyncio.run(run_h1(cfg, fake_benchmark(1), fake_llm()))
    lines = {d["candidate"]: d for d in map(json.loads, path.read_text().splitlines())}
    assert [c["agent"] for c in lines["critic"]["chats"]] == ["Critic", "Solver"]
    assert [c["agent"] for c in lines["sc"]["chats"]] == ["Solver"] * 3
    assert lines["critic"]["correct"] and lines["critic"]["chats"][1]["messages"][-1]["role"] == "assistant"
