"""scripts/smoke.py end to end with an injected FakeLLM: all checks pass on a healthy run, and each
kind of breakage is caught."""

from __future__ import annotations

import json
import sys
from dataclasses import replace

from feedback_value import records
from feedback_value.runtime.llm import FakeLLM, FakeReply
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
    assert out.count("PASS  ") == 8 and "FAIL" not in out  # no MuSiQue cache check on this benchmark
    episodes = list(records.read_episodes(tmp_path / "fake.episodes.jsonl"))
    assert len(episodes) == 2 * len(records.CANDIDATES) and {e.arm for e in episodes} == {"branch"}
    assert {e.seed for e in episodes} == {0}  # R = 1


def test_truncated_calls_fail_the_run(tmp_path, capsys):
    def script(messages, tools, seed):
        return FakeReply("cut", finish_reason="length")

    ok, out = run(tmp_path, capsys, FakeLLM(script))
    assert not ok and "FAIL  truncated-call rate" in out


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
    assert "PASS  MuSiQue retrieval cache replays identical results" in out and out.count("PASS  ") == 10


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
