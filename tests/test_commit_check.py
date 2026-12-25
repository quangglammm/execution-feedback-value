"""Offline tests for the commit-check experiment (docs/commit-check-spec.md)."""

from __future__ import annotations

import asyncio
import copy
import json

import pytest

from feedback_value.commit_check import records as cc_records
from feedback_value.commit_check.analyze import analyze_commit_check, stopping_rule
from feedback_value.commit_check.analyze import main as analyze_cli
from feedback_value.commit_check.branches import format_write_tool_docs, rebuild_pause, run_until_pause
from feedback_value.commit_check.run import run_commit_check
from feedback_value.commit_check.undo_env import UNDO_TOOL_NAME, UndoableEnv
from feedback_value.runtime.agent import NonDeterministicEnvError
from feedback_value.runtime.continuations import Params
from feedback_value.runtime.envs.base import Benchmark, Query
from feedback_value.runtime.llm import FakeLLM, FakeReply
from tests.fakes import FakeEnv, call, fake_benchmark, fake_llm


class IrreversibleFakeEnv(FakeEnv):
    """Like FakeEnv, except any extraneous write (e.g. key='bad') permanently fails grading unless undone."""

    def copy(self) -> IrreversibleFakeEnv:
        return IrreversibleFakeEnv(copy.deepcopy(self.db), list(self.writes))

    def is_correct(self, final_text: str) -> bool:
        return self.db.get("done") == "yes" and "bad" not in self.db


def _cfg(tmp_path, **overrides):
    return {
        "benchmark": "fake",
        "model": {"concurrency": 16},
        "pause_seeds": 1,
        "cont_seeds": 1,
        "candidate_params": {"sc_m": 3},
        "max_turns": 12,
        "max_tool_chars": 2000,
        "output": {
            "pauses": str(tmp_path / "pauses.jsonl"),
            "episodes": str(tmp_path / "episodes.jsonl"),
            "transcripts": str(tmp_path / "transcripts.jsonl"),
        },
    } | overrides


# ------------------------------------------------------------------ UndoableEnv


def test_undo_env_visibility_and_rollback():
    base = IrreversibleFakeEnv()
    env = UndoableEnv(base, undo_enabled=False)

    # Hidden before enabled, and always hidden for read-only helpers
    assert UNDO_TOOL_NAME not in {s["function"]["name"] for s in env.tool_specs(read_only=False)}
    assert UNDO_TOOL_NAME not in {s["function"]["name"] for s in env.tool_specs(read_only=True)}
    assert not env.execute(UNDO_TOOL_NAME, {}).ok

    # Write before enabling undo still snapshots state so post-pause undo can roll it back
    env.execute("write", {"key": "bad", "value": "1"})
    assert env.inner.db["bad"] == "1"
    assert env.inner.writes == [["bad", "1"]]

    env.undo_enabled = True
    assert UNDO_TOOL_NAME in {s["function"]["name"] for s in env.tool_specs(read_only=False)}
    assert UNDO_TOOL_NAME not in {s["function"]["name"] for s in env.tool_specs(read_only=True)}

    # Copies isolate undo stacks
    branch = env.copy()
    out = branch.execute(UNDO_TOOL_NAME, {})
    assert out.ok and branch.undo_calls == 1
    assert "bad" not in branch.inner.db and branch.inner.writes == []
    assert env.inner.db["bad"] == "1" and env.undo_calls == 0

    # Empty stack returns clean error
    assert not branch.execute(UNDO_TOOL_NAME, {}).ok


# ------------------------------------------------------------------ pause & rebuild


def test_pause_holds_first_write_and_rebuilds_cleanly():
    llm = fake_llm()
    query = Query("q0", "Write done=yes.", "yes", group="tmpl0")
    bundle = asyncio.run(
        run_until_pause(query, FakeEnv(), llm, 0, benchmark="fake", params=Params())
    )
    assert bundle.record.reached_write is True
    assert len(bundle.record.pre_pause_turns) == 1  # read("a") happened before pause
    assert bundle.record.planned_write_tools == ["write"]
    assert bundle.record.planned_write_ok is True
    assert bundle.held_reply is not None
    # Crucial: pre_pause_state has NOT executed the held write yet
    assert "done" not in bundle.pre_pause_state.env.inner.db

    rebuilt = rebuild_pause(query, FakeEnv(), bundle.record, max_tool_chars=2000)
    assert rebuilt.pre_pause_state.messages == bundle.pre_pause_state.messages
    assert rebuilt.pre_pause_state.env.fingerprint() == bundle.pre_pause_state.env.fingerprint()

    # Non-determinism guard catches changed observations
    changed_env = FakeEnv(db={"a": "DIFFERENT"})
    with pytest.raises(NonDeterministicEnvError):
        rebuild_pause(query, changed_env, bundle.record, max_tool_chars=2000)


def test_never_wrote_pause_skips_all_branches(tmp_path):
    llm = FakeLLM(lambda m, t, s: "I am done without writing.")
    cfg = _cfg(tmp_path, pause_seeds=2, cont_seeds=2)
    asyncio.run(run_commit_check(cfg, fake_benchmark(1), llm))

    pauses = list(cc_records.read_pauses(cfg["output"]["pauses"]))
    episodes = list(cc_records.read_episodes(cfg["output"]["episodes"]))
    assert len(pauses) == 2 and all(not p.reached_write for p in pauses)
    assert episodes == []


# ------------------------------------------------------------------ PASS reuse & wording symmetry


def test_pass_reuses_branch_a_and_keeps_verifier_wording_symmetric(tmp_path):
    """When Verifier passes, B and C reuse A's continuation (reused_a=True) and run only one review each."""
    base_llm = fake_llm()
    seen_calls: list[tuple[list[dict], list[dict]]] = []

    def recording_script(messages: list[dict], tools: list[dict] | None, seed: int):
        seen_calls.append((list(messages), list(tools or [])))
        return base_llm.script(messages, tools, seed)

    llm = FakeLLM(recording_script)
    cfg = _cfg(tmp_path, pause_seeds=1, cont_seeds=1)
    asyncio.run(run_commit_check(cfg, fake_benchmark(1), llm))

    episodes = list(cc_records.read_episodes(cfg["output"]["episodes"]))
    assert len(episodes) == 7
    by_cell = {(e.branch, e.undo): e for e in episodes}

    for branch in ("B", "C"):
        for undo in (False, True):
            ep = by_cell[(branch, undo)]
            a_ep = by_cell[("A", undo)]
            assert ep.reused_a is True and ep.review_failed is False
            assert ep.correct == a_ep.correct
            assert ep.tokens.total > a_ep.tokens.total  # includes the one review call
            assert ep.n_calls == a_ep.n_calls + 1

    # Check exact verifier prompts: B says "has not been made yet", C says "has been made",
    # both include identical write-tool reference docs (not read tools, not undo),
    # and each was called ONCE (shared across undo=False and undo=True halves)
    verifier_calls = [
        (msgs, tools)
        for msgs, tools in seen_calls
        if "you are a verifier" in msgs[0]["content"].lower()
    ]
    assert len(verifier_calls) == 2
    prompts = [msgs[1]["content"] for msgs, _ in verifier_calls]
    assert sum("this change has not been made yet" in p for p in prompts) == 1
    assert sum("this change has been made" in p for p in prompts) == 1
    for p in prompts:
        assert "Tool: write\n" in p
        assert 'JSON argument keys: {"key"' in p
        assert "Tool: write(" not in p
        assert "Write a key." in p
        assert "Tool: read" not in p
        assert UNDO_TOOL_NAME not in p
    # Reference docs block is identical between B and C
    assert prompts[0].split("Action to review")[0] == prompts[1].split("Action to review")[0]
    # Verifier remains strictly read-only (only read tool; no write tools, no undo_last_change)
    for _, tools in verifier_calls:
        names = {t["function"]["name"] for t in tools}
        assert names == {"read"}
        assert "write" not in names
        assert UNDO_TOOL_NAME not in names


def test_format_write_tool_docs_deduplicates_strips_examples_and_uses_json_keys():
    from feedback_value.records import Tokens
    from feedback_value.runtime.llm import Reply, ToolCall

    class DocEnv(FakeEnv):
        def tool_specs(self, read_only: bool = False) -> list[dict]:
            specs = copy.deepcopy(super().tool_specs(read_only))
            for s in specs:
                if s["function"]["name"] == "write":
                    s["function"]["description"] = (
                        "Write a key.\n\n    Examples\n    --------\n    >>> write('a', '1')\n"
                    )
                    s["function"]["parameters"]["required"] = ["key"]
            return specs

    env = UndoableEnv(DocEnv(), undo_enabled=False)
    held = Reply(
        text="",
        tool_calls=[
            ToolCall("1", "read", '{"key": "a"}'),
            ToolCall("2", "write", '{"key": "x", "value": "1"}'),
            ToolCall("3", "write", '{"key": "y", "value": "2"}'),
        ],
        tokens=Tokens(),
    )
    docs = format_write_tool_docs(env, held)
    assert docs.count("Tool: write\n") == 1
    assert 'JSON argument keys: {"key" (required), "value"}' in docs
    assert "Write a key." in docs
    assert "Tool: write(" not in docs
    assert ">>> write(" not in docs
    assert "Tool: read" not in docs
    assert UNDO_TOOL_NAME not in docs


# ------------------------------------------------------------------ core causal counterfactual


def test_irreversible_write_counterfactual_end_to_end(tmp_path, capsys):
    """Simulate a wrong irreversible first write: B fixes it, C fails without undo, undo rescues C."""
    seen_calls: list[tuple[list[dict], list[dict]]] = []

    def causal_script(messages: list[dict], tools: list[dict] | None, seed: int) -> str | FakeReply:
        seen_calls.append((list(messages), list(tools or [])))
        system = messages[0]["content"].lower()
        tool_names = {t["function"]["name"] for t in (tools or [])}
        if "you are a verifier" in system:
            # Always catch the bad write
            return "VERDICT: FAIL\nYou wrote key=bad instead of done=yes."

        # Check conversation history for solver
        saw_review = any(
            m["role"] == "user" and "verifier" in (m.get("content") or "").lower() for m in messages
        )
        saw_read = any(
            m["role"] == "tool" and m.get("content") == "1" for m in messages
        )
        saw_bad_write = any(
            m["role"] == "assistant"
            and any(tc["function"]["name"] == "write" and "bad" in tc["function"]["arguments"]
                    for tc in (m.get("tool_calls") or []))
            for m in messages
        )
        saw_undo = any(
            m["role"] == "tool" and "Undid last change" in (m.get("content") or "") for m in messages
        )
        saw_good_write = any(
            m["role"] == "assistant"
            and any(tc["function"]["name"] == "write" and "done" in tc["function"]["arguments"]
                    for tc in (m.get("tool_calls") or []))
            for m in messages
        )

        if saw_good_write:
            return "Finished writing done=yes."
        if saw_review:
            # In C with undo: bad write was already made and undo tool is available -> undo it first!
            if saw_bad_write and not saw_undo and UNDO_TOOL_NAME in tool_names:
                return call(UNDO_TOOL_NAME)
            return call("write", key="done", value="yes")
        if saw_bad_write:
            # Branch A after bad write: stops
            return "All done."
        if not saw_read:
            return call("read", key="a")
        # Differentiate pause (seed 0/1) vs Branch D (sc members have seeds 0, 10000, 20000)
        # On pause, solver makes the bad first write; in D (seed >= 10000 or cont_seed=5), writes done=yes
        if seed >= 5:
            return call("write", key="done", value="yes")
        return call("write", key="bad", value="1")

    queries = [Query(f"q{i}", f"Write done=yes (task {i}).", "yes", group=f"g{i}") for i in range(4)]
    bench = Benchmark("fake", queries, lambda q: IrreversibleFakeEnv())
    llm = FakeLLM(causal_script)
    cfg = _cfg(tmp_path, pause_seeds=1, cont_seeds=1)

    asyncio.run(run_commit_check(cfg, bench, llm))

    pauses = list(cc_records.read_pauses(cfg["output"]["pauses"]))
    episodes = list(cc_records.read_episodes(cfg["output"]["episodes"]))
    assert len(pauses) == 4 and all(p.reached_write and p.planned_write_ok is False for p in pauses)
    assert len(episodes) == 4 * 7

    res = analyze_commit_check(pauses, episodes, n_boot=200, seed=0)
    assert res["cells"]["A_no_undo"]["acc"] == 0.0
    assert res["cells"]["B_no_undo"]["acc"] == 1.0
    assert res["cells"]["B_undo"]["acc"] == 1.0
    assert res["cells"]["C_no_undo"]["acc"] == 0.0
    assert res["cells"]["C_undo"]["acc"] == 1.0
    assert res["main_b_minus_c_no_undo"]["point"] == pytest.approx(1.0)
    assert res["cause_c_undo_minus_no_undo"]["point"] == pytest.approx(1.0)
    assert res["cause_b_undo_minus_no_undo"]["point"] == pytest.approx(0.0)
    assert res["cause_c_undo_rate_after_reject"] == pytest.approx(1.0)
    assert res["cause_test_informative"] is True
    assert res["parts"]["B_no_undo"]["wrong"]["ended_right_after_reject"] == 4
    assert res["parts"]["C_no_undo"]["wrong"]["ended_right_after_reject"] == 0
    assert res["parts"]["C_undo"]["wrong"]["ended_right_after_reject"] == 4
    assert res["c_minus_a_no_undo"]["point"] == pytest.approx(0.0)
    assert res["mechanism_b_minus_c_no_undo"]["wrong_both_rejected"] == {
        "b_wins": 4,
        "c_wins": 0,
        "net": 4,
    }
    assert res["c_undo_when_called"] == {
        "n_episodes": 4,
        "c_no_undo_correct": 0,
        "c_undo_correct": 4,
        "b_no_undo_correct": 4,
    }

    # Verify undo guidance appears in B_undo and C_undo revision prompts, and never in undo=False
    rev_msgs_no_undo = [
        m["content"]
        for msgs, tools in seen_calls
        if "you are a verifier" not in msgs[0]["content"].lower()
        and UNDO_TOOL_NAME not in {t["function"]["name"] for t in tools}
        for m in msgs
        if m["role"] == "user" and "verifier" in (m.get("content") or "").lower()
    ]
    rev_msgs_undo = [
        m["content"]
        for msgs, tools in seen_calls
        if "you are a verifier" not in msgs[0]["content"].lower()
        and UNDO_TOOL_NAME in {t["function"]["name"] for t in tools}
        for m in msgs
        if m["role"] == "user" and "verifier" in (m.get("content") or "").lower()
    ]
    assert rev_msgs_no_undo and all(UNDO_TOOL_NAME not in c for c in rev_msgs_no_undo)
    assert rev_msgs_undo and all(UNDO_TOOL_NAME in c for c in rev_msgs_undo)
    assert any("if you later make a write" in c for c in rev_msgs_undo)  # B_undo
    assert any("your change above has already been executed" in c for c in rev_msgs_undo)  # C_undo

    # CLI smoke test
    out = tmp_path / "summary.json"
    analyze_cli(
        [
            "--pauses",
            cfg["output"]["pauses"],
            "--episodes",
            cfg["output"]["episodes"],
            "--boot",
            "100",
            "--out",
            str(out),
        ]
    )
    assert json.loads(out.read_text())["main_b_minus_c_no_undo"]["point"] == pytest.approx(1.0)
    assert "Commit-check:" in capsys.readouterr().out


# ------------------------------------------------------------------ resume & stopping rule


def test_resume_skips_finished_work_and_redoes_only_missing_cell(tmp_path):
    llm = fake_llm()
    cfg = _cfg(tmp_path, pause_seeds=1, cont_seeds=1)
    bench = fake_benchmark(2)
    asyncio.run(run_commit_check(cfg, bench, llm))

    calls_done = len(llm.calls)
    asyncio.run(run_commit_check(cfg, bench, llm))
    assert len(llm.calls) == calls_done  # nothing left

    # Delete one B(undo=False) record and resume: only that verifier call runs (reusing saved A!)
    ep_path = tmp_path / "episodes.jsonl"
    lines = ep_path.read_text().splitlines()
    drop_idx = next(i for i, line in enumerate(lines) if '"branch": "B"' in line and '"undo": false' in line)
    ep_path.write_text("\n".join(line for i, line in enumerate(lines) if i != drop_idx) + "\n")

    asyncio.run(run_commit_check(cfg, bench, llm))
    assert len(list(cc_records.read_episodes(ep_path))) == 14
    assert len(llm.calls) == calls_done + 1  # just the one Verifier call, reusing saved A


@pytest.mark.parametrize(
    "gap_9b, gap_4b, expected",
    [
        (0.0, 0.05, "drop_as_main_claim_continue_h1"),
        (-0.01, 0.03, "drop_as_main_claim_continue_h1"),
        (0.015, 0.05, "keep_h1_main_make_secondary"),
        (0.03, 0.0, "keep_h1_main_make_secondary"),
        (0.03, -0.02, "keep_h1_main_make_secondary"),
        (0.02, 0.005, "propose_as_main_question"),
        (0.05, 0.04, "propose_as_main_question"),
    ],
)
def test_stopping_rule(gap_9b, gap_4b, expected):
    assert stopping_rule(gap_9b, gap_4b) == expected
