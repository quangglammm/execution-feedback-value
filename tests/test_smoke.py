"""scripts/smoke.py end to end with an injected FakeLLM: all checks pass on a healthy run, and each
kind of breakage is caught."""

from __future__ import annotations

import json
import sys
from dataclasses import replace

from feedback_value import records
from feedback_value.records import Tokens
from feedback_value.runtime.llm import FakeLLM, FakeReply, Reply
from scripts import smoke
from tests.fakes import fake_benchmark, fake_llm
from tests.test_musique_check import ROW_A, ROW_B

CFG = {
    "benchmark": "fake",
    "model": {"name": "fake", "concurrency": 16},
    "candidate_params": {"sc_m": 2},
    "max_turns": 6,
    "max_tool_chars": 2000,
}


def run(tmp_path, capsys, llm, cfg=CFG, n=2, benchmark=None):
    ok = smoke.run_smoke(cfg, n, llm, tmp_path, benchmark or fake_benchmark(n))
    return ok, capsys.readouterr().out


def test_a_healthy_run_passes_every_check(tmp_path, capsys):
    ok, out = run(tmp_path, capsys, fake_llm())
    assert ok, out
    assert out.count("PASS  ") == 10 and "FAIL" not in out  # no MuSiQue cache check on this benchmark
    episodes = list(records.read_episodes(tmp_path / "fake.episodes.jsonl"))
    assert {(e.arm, e.candidate, e.seed) for e in episodes} == {
        (arm, c, 0) for arm in ("branch", "native") for c in records.CANDIDATES
    }
    assert len(episodes) == 2 * 2 * len(records.CANDIDATES)
    assert {e.arm for e in episodes if e.fault_injected} == {"branch"}
    assert "1 of 1 expected, 0 episodes mislabelled" in out  # a third of two queries, rounded


def test_a_missing_or_mislabelled_injected_error_is_caught(tmp_path, capsys):
    run(tmp_path, capsys, fake_llm())
    step1s = list(records.read_step1(tmp_path / "fake.step1.jsonl"))
    episodes = list(records.read_episodes(tmp_path / "fake.episodes.jsonl"))
    cfg, queries = smoke.smoke_config(CFG, 2, tmp_path), fake_benchmark(2).queries
    assert smoke.check_injected_errors(cfg, queries, step1s, episodes)
    none_injected = [replace(s, fault_injected=False) for s in step1s]
    assert not smoke.check_injected_errors(cfg, queries, none_injected, episodes)
    real_result = [replace(s, observation="1") for s in step1s]
    assert not smoke.check_injected_errors(cfg, queries, real_result, episodes)
    native = [replace(e, fault_injected=True) if e.arm == "native" else e for e in episodes]
    assert not smoke.check_injected_errors(cfg, queries, step1s, native)
    capsys.readouterr()


def llm_with_logprobs():
    """The fake model, but every reply carries token logprobs, as a server asked for them would give."""
    base = fake_llm()

    def script(messages, tools, seed):
        reply = base.script(messages, tools, seed)
        reply = FakeReply(reply) if isinstance(reply, str) else reply
        return replace(reply, token_logprobs=reply.token_logprobs or [["x", -0.5, [["x", -0.5]]]])

    return FakeLLM(script)


def test_one_token_calls_end_in_length_but_are_not_runaways(tmp_path, capsys):
    tap = smoke.UsageTap(fake_llm())
    ok = smoke.run_smoke(CFG, 2, tap, tmp_path, fake_benchmark(2))
    out = capsys.readouterr().out
    one_token = [r for r, own in zip(tap.replies, tap.own_limit, strict=True) if own]
    assert len(one_token) == 2 and {r.finish_reason for r in one_token} == {"length"}  # one P(True) per query
    assert ok, out
    assert "PASS  truncated-call rate under 0.5%   [0/" in out and "PASS  ledger totals agree" in out


def test_the_truncation_check_ignores_only_calls_with_their_own_limit(capsys):
    def tap_of(*calls: tuple[str, bool]) -> smoke.UsageTap:  # (finish_reason, asked for its own max_tokens)
        tap = smoke.UsageTap(fake_llm())
        tap.replies = [Reply("", [], Tokens(5, 0, 1), finish) for finish, _ in calls]
        tap.own_limit = [own for _, own in calls]
        return tap

    healthy = [("stop", False)] * 100
    assert smoke.check_truncation([], tap_of(*healthy, ("length", True), ("length", True)))
    assert not smoke.check_truncation([], tap_of(*healthy, ("length", False)))  # 1 in 101 is over 0.5%
    assert not smoke.check_truncation([], tap_of(("length", False), ("length", True)))
    capsys.readouterr()


def test_truncated_calls_fail_the_run(tmp_path, capsys):
    def script(messages, tools, seed):
        return FakeReply("cut", finish_reason="length")

    ok, out = run(tmp_path, capsys, FakeLLM(script))
    assert not ok and "FAIL  truncated-call rate" in out


def test_thinking_with_thinking_off_fails_the_run(tmp_path, capsys):
    base = fake_llm()

    def script(messages, tools, seed):  # thinks only after a tool result
        reply = base.script(messages, tools, seed)
        reply = FakeReply(reply) if isinstance(reply, str) else reply
        return replace(reply, thinking=50 if messages[-1]["role"] == "tool" else 0)

    ok, out = run(tmp_path, capsys, FakeLLM(script))
    assert not ok and "FAIL  thinking is really off" in out and ": 0 at the start of a turn" in out
    thinking_on = CFG | {"model": CFG["model"] | {"thinking": True}}
    ok, out = run(tmp_path / "on", capsys, FakeLLM(script), cfg=thinking_on)
    assert ok and "NOTE  thinking is on" in out


def test_without_requested_logprobs_the_signals_are_noted_not_checked(tmp_path, capsys):
    ok, out = run(tmp_path, capsys, fake_llm())  # CFG asks for no logprobs, and the fake gives none
    assert ok and "NOTE  logprobs not requested or probe off" in out
    step1s = list(records.read_step1(tmp_path / "fake.step1.jsonl"))
    assert all(s.token_logprobs is None for s in step1s)
    assert all(s.p_true_tokens is not None for s in step1s)  # P(True) is still asked, and still paid for


def test_requested_logprobs_must_reach_every_step1_record(tmp_path, capsys):
    cfg = {**CFG, "model": {**CFG["model"], "logprobs": 5}}
    ok, out = run(tmp_path / "served", capsys, llm_with_logprobs(), cfg)
    assert ok, out
    assert "PASS  step 1 saved token logprobs, and P(True) is present on at least half" in out
    assert "token_logprobs 2/2, p_true 2/2" in out

    ok, out = run(
        tmp_path / "none", capsys, fake_llm(), cfg
    )  # no logprobs on step 1, though they were asked for
    assert not ok and "FAIL  step 1 saved token logprobs" in out and "token_logprobs 0/2, p_true 2/2" in out


def test_p_true_must_be_present_on_at_least_half_of_step1(tmp_path, capsys):
    cfg = {**CFG, "model": {**CFG["model"], "logprobs": 5}}
    run(tmp_path, capsys, llm_with_logprobs(), cfg)
    first, second = records.read_step1(tmp_path / "fake.step1.jsonl")
    assert smoke.check_uncertainty_signals(cfg, [first, replace(second, p_true=None)])  # 1 of 2
    assert not smoke.check_uncertainty_signals(
        cfg, [replace(first, p_true=None), replace(second, p_true=None)]
    )
    assert not smoke.check_uncertainty_signals(cfg, [first, replace(second, token_logprobs=None)])
    off = {**cfg, "telemetry": {"probe": False}}
    assert smoke.check_uncertainty_signals(off, [replace(first, token_logprobs=None, p_true=None)])
    capsys.readouterr()


def test_a_model_error_is_reported(tmp_path, capsys):
    base = fake_llm()

    def script(messages, tools, seed):
        if "verifier" in messages[0]["content"].lower():
            raise RuntimeError("server fell over")
        return base.script(messages, tools, seed)

    ok, out = run(tmp_path, capsys, FakeLLM(script))
    assert not ok and "FAIL  no exceptions logged" in out and "server fell over" in out


def test_ledger_check_catches_a_miscount(tmp_path, capsys):
    llm = smoke.UsageTap(fake_llm())
    smoke.run_smoke(CFG, 1, llm, tmp_path, fake_benchmark(1))
    capsys.readouterr()
    step1s = list(records.read_step1(tmp_path / "fake.step1.jsonl"))
    episodes = list(records.read_episodes(tmp_path / "fake.episodes.jsonl"))
    assert (
        smoke.check_ledger_matches_server(step1s, episodes, smoke.UsageTap(fake_llm())) is False
    )  # empty tap
    episodes[0] = replace(episodes[0], tokens=episodes[0].tokens + records.Tokens(input=1))
    assert smoke.check_branched_include_step1(step1s, episodes)  # still fine
    tap = llm  # the tap that saw the real run
    assert smoke.check_ledger_matches_server(step1s, episodes, tap) is False
    capsys.readouterr()


def musique_cfg(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [ROW_A, ROW_B]) + "\n")
    return {**CFG, "benchmark": "musique", "data_path": str(path), "query_seed": 0, "limit": 2}


def musique_llm(answer="The answer is x."):
    """Search once with the question, then answer; helpers answer in prose."""

    def script(messages, tools, seed):
        system = messages[0]["content"].lower()
        if any(
            f"you are a {r}" in system
            for r in ("planner", "verifier", "critic", "manager", "specialist", "debater")
        ):
            return "VERDICT: PASS" if "verifier" in system else "Search for the author, then the birthplace."
        if any(m["role"] == "tool" for m in messages):
            return answer
        return FakeReply(tool_calls=[("search", json.dumps({"query": "author of Zebra Book"}))])

    return FakeLLM(script)


def test_musique_run_also_checks_the_retrieval_cache(tmp_path, capsys):
    ok, out = (
        smoke.run_smoke(musique_cfg(tmp_path), 2, musique_llm(), tmp_path / "out"),
        capsys.readouterr().out,
    )
    assert ok, out
    assert "PASS  MuSiQue retrieval cache replays identical results" in out and out.count("PASS  ") == 12
    assert "0 of 0 expected" in out  # the control is WorkBench-only, so MuSiQue never has injected errors


def test_an_answer_that_copies_the_prompt_fails_the_run(tmp_path, capsys):
    llm = musique_llm("The answer is 1600. The short answer is 1600.")
    ok = smoke.run_smoke(musique_cfg(tmp_path), 2, llm, tmp_path / "out")
    assert not ok and "FAIL  no final answer copies the prompt" in capsys.readouterr().out


def test_copied_wording_is_told_apart_from_real_answers():
    for copied in [
        "1600. The short answer is 1600",
        '<answer>"',
        "just the name, date or number",
        "The answer is not found",
    ]:
        assert smoke.copies_the_prompt(copied), copied
    for real in ["1600", "Sea, Air, and Land", "the Politburo", "not found in the passages", ""]:
        assert not smoke.copies_the_prompt(real), real


def test_everything_printed_is_also_saved_to_the_log(tmp_path, capsys):
    with smoke.logged_to(tmp_path / "run" / "smoke.log"):
        print("PASS  a check")
        print("FAILED an episode", file=sys.stderr)
    print("after the run")
    assert (tmp_path / "run" / "smoke.log").read_text() == "PASS  a check\nFAILED an episode\n"
    shown = capsys.readouterr()
    assert shown.out == "PASS  a check\nafter the run\n" and shown.err == "FAILED an episode\n"
