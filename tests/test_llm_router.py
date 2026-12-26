"""The LLM router: prompt, calls and scores, and the analysis on runs where we know what step 1 is worth."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import replace

import numpy as np
import pytest
import yaml

from feedback_value.analysis.features import query_features
from feedback_value.analysis.info_value import Settings, run_router
from feedback_value.analysis.outcomes import build_outcomes
from feedback_value.llm_router import analyze as an
from feedback_value.llm_router import control, routers, run
from feedback_value.llm_router import records as rr
from feedback_value.llm_router.prompt import build_messages, parse_answer, prompt_hash
from feedback_value.records import CANDIDATES, Tokens, append
from feedback_value.runtime.envs.workbench import FALLBACK_PREAMBLE
from feedback_value.runtime.faults import FAULT_MESSAGE
from feedback_value.runtime.llm import FakeLLM, FakeReply
from tests import synthetic

FAST = Settings(n_boot=200, n_splits=1, seed=1)
CONFIGS = ("configs/llm_router_4b.yaml", "configs/llm_router_9b.yaml")


def make_step1(n: int = 4, benchmark: str = "musique"):
    return synthetic.make_runs(n_queries=n, benchmark=benchmark)[0]


def first_token(**probabilities: float) -> list[list]:
    """n3=0.5 means that the token "3" had probability 0.5."""
    return [[name.removeprefix("n"), math.log(p)] for name, p in probabilities.items()]


# ------------------------------------------------------------------ the prompt


def test_the_two_prompts_differ_only_in_step_1():
    record = make_step1(1)[0]
    for ask in ("score", "write"):
        blind = build_messages(record, ask=ask, sees_step1=False, preamble="Today.")
        seeing = build_messages(record, ask=ask, sees_step1=True, preamble="Today.")
        assert blind[0] == seeing[0] and blind[0]["content"].startswith("Today. You assign work")
        shown = f"First step:\nlook it up\nTool call: search({{}})\nTool result: {record.observation}\n\n"
        assert seeing[1]["content"].replace(shown, "") == blind[1]["content"]
        assert record.observation not in blind[1]["content"]


def test_options_are_the_candidates_in_order():
    system = build_messages(make_step1(1)[0], ask="score", sees_step1=False)[0]["content"]
    lines = system.split("\n")[1:]
    assert [line.split(".")[0] for line in lines] == list(routers.NUMBERS) and len(lines) == len(CANDIDATES)
    assert "Three copies" in lines[CANDIDATES.index("sc")]
    assert "Two debaters" in lines[CANDIDATES.index("debate")]


@pytest.mark.parametrize(
    "text, option",
    [
        ("Option 3 is good, 5 is not.\nAnswer: 3", 2),
        ("**Answer: 8**", 7),
        ("Answer: <2>.", 1),
        ("Answer: 1\nNo, wait.\nAnswer: 4", 3),
        ("One agent is enough. Answer: 4", 3),
        ("Answer: 1\nNo, wait. **Answer:** 4.\n", 3),
        ("Answer: 2 would be wrong here.", None),
        ("One agent is enough. Answer: 12", None),
        ("One agent is enough. Answer: 1 or 2", None),
        ("The answer is 3", None),
        ("Answer: 9", None),
        ("Answer: 12", None),
        ("Answer:\n3", None),
        ("", None),
    ],
)
def test_parse_answer(text, option):
    assert parse_answer(text) == option


def test_prompt_hash_changes_with_the_wording(monkeypatch):
    preambles = {"musique": "", "workbench": "Today."}
    before = prompt_hash(preambles)
    assert before == prompt_hash(dict(reversed(preambles.items())))
    assert before != prompt_hash(preambles | {"workbench": "Tomorrow."})
    monkeypatch.setitem(run.build_messages.__globals__["OPTIONS"], "alone", "The agent goes on.")
    assert before != prompt_hash(preambles)


# ------------------------------------------------------------------ the calls


def config(tmp_path, **changes) -> dict:
    return {
        "model": {"name": "fake"},
        "prompt_hash": None,
        "write_first": True,
        "write_max_tokens": 256,
        "preambles": {"musique": "", "workbench": "Today."},
        "output_dir": str(tmp_path),
    } | changes


def reader(messages, tools, seed):
    """Prefers option 4 when it can see an error, and option 1 otherwise."""
    text = messages[-1]["content"]
    pick = 4 if "error" in text.lower() else 1
    if "Explain" in text:
        return f"Because it fits.\nAnswer: {pick}"
    alternatives = [[str(i), math.log(0.65 if i == pick else 0.05)] for i in range(1, 9)]
    return FakeReply(str(pick), token_logprobs=[[str(pick), math.log(0.65), alternatives]])


def test_eval_calls_and_the_controls_half(tmp_path):
    step1, cfg, llm = make_step1(10), config(tmp_path), FakeLLM(reader)
    calls = run.plan_calls(cfg, "eval", "musique", step1)
    assert len(calls) == 10 * 4 + 5
    assert asyncio.run(run.run_calls(calls, llm, cfg)) == 0

    real = list(rr.read(tmp_path / "musique.jsonl"))
    edited = list(rr.read(tmp_path / "control_musique.jsonl"))
    assert len(real) == 40 and not any(r.fault_injected for r in real)
    assert len(edited) == 5 and all(r.fault_injected and r.sees_step1 and r.ask == "score" for r in edited)
    assert sum(FAULT_MESSAGE in str(messages) for messages, _ in llm.calls) == 5
    assert set(llm.asked_max_tokens) == {1, 256}
    assert sum(r.tokens.total for r in real + edited) == sum(t.total for t in llm.usage)
    assert all((r.first_token is None) == (r.ask == "write") for r in real)

    n_calls = len(llm.calls)  # a second run finds everything there
    asyncio.run(run.run_calls(calls, llm, cfg))
    assert len(llm.calls) == n_calls


def test_only_musique_eval_has_control_calls(tmp_path):
    step1, cfg = make_step1(10), config(tmp_path, write_first=False)
    assert len(run.plan_calls(cfg, "eval", "workbench", step1)) == 20
    dev = run.plan_calls(cfg, "dev", "musique", step1)
    assert len(dev) == 20 and {c.max_tokens for c in dev} == {run.DEV_SCORE_TOKENS}


def test_a_failed_call_is_not_recorded_and_is_made_again(tmp_path):
    step1, cfg = make_step1(2), config(tmp_path, write_first=False)
    calls = run.plan_calls(cfg, "dev", "musique", step1)
    assert asyncio.run(run.run_calls(calls, FakeLLM(lambda *_: "1"), cfg)) == 4  # no log-probabilities
    assert not list(rr.read(tmp_path / "dev_musique.jsonl"))
    assert asyncio.run(run.run_calls(calls, FakeLLM(reader), cfg)) == 0


def test_dev_checks_see_a_sentence_and_missing_numbers(tmp_path):
    cfg = config(tmp_path)
    calls = run.plan_calls(cfg, "dev", "musique", make_step1(5))
    asyncio.run(run.run_calls(calls, FakeLLM(reader), cfg))
    good = list(rr.read(tmp_path / "dev_musique.jsonl"))
    assert [share for share, _ in run.dev_checks(good, True).values()] == [1.0, 1.0, 1.0]
    assert run.report_dev(cfg, ["musique"])
    bad = [replace(r, text="1 because the", first_token=first_token(n1=0.9)) for r in good]
    assert [share for share, _ in run.dev_checks(bad, True).values()] == [0.0, 0.0, 0.0]
    assert [share for share, _ in run.dev_checks([], True).values()] == [0.0, 0.0, 0.0]


def test_eval_needs_the_committed_hash(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config(tmp_path, inputs={"eval": {}})))
    with pytest.raises(SystemExit, match="must pass the dev checks"):
        run.main(["--config", str(path), "--stage", "eval"])


def test_step1_must_be_the_frozen_split(tmp_path):
    path = tmp_path / "step1.jsonl"
    path.write_text("")
    with pytest.raises(SystemExit, match="split"):
        run.load_step1({"inputs": {"dev": {"musique": str(path)}}}, "dev", "musique")


@pytest.mark.parametrize("path", CONFIGS)
def test_configs_ask_as_the_document_says(path):
    cfg = yaml.safe_load(open(path))
    llm = run.build_llm(cfg["model"])
    assert (llm.temperature, llm.presence_penalty, llm.top_p, llm.top_k) == (0.0, 0.0, 1.0, None)
    assert llm.logprobs == 20 and not llm.thinking
    assert cfg["preambles"] == {"workbench": FALLBACK_PREAMBLE, "musique": ""}
    assert cfg["write_first"] == ("4b" in path)


# ------------------------------------------------------------------ scores


def test_option_logprobs_add_spellings_and_fill_missing():
    tokens = [["3", math.log(0.5)], [" 3", math.log(0.1)], ["1", math.log(0.2)], ["Option", math.log(0.01)]]
    logs, n_returned = routers.option_logprobs(tokens)
    p = np.exp(logs)
    assert n_returned == 2 and p.sum() == pytest.approx(1)
    assert p[2] / p[0] == pytest.approx(3)  # (0.5 + 0.1) / 0.2
    assert p[7] / p[0] == pytest.approx(0.05)  # the lowest probability that was returned


def test_no_number_at_all_gives_equal_scores():
    logs, n_returned = routers.option_logprobs(first_token(The=0.9))
    assert n_returned == 0 and np.allclose(np.exp(logs), 1 / 8)


def test_scores_are_floored_and_scaled():
    reads = routers.Reads(np.array([[-0.5, -30.0]]), np.zeros(1))
    assert reads.scores.tolist() == [[-0.05, -1.0]]


def test_select_never_drops_or_guesses():
    def record(q, **changes):
        base = rr.ReadRecord("musique", q, 0, "m", "h", "score", True, False, "1", [], Tokens(), True)
        return replace(base, **changes)

    rows = [record("b"), record("a"), record("a", ask="write")]
    assert [r.query_id for r in rr.select(rows, ["a", "b"], ask="score")] == ["a", "b"]
    with pytest.raises(ValueError, match="1 of 3"):
        rr.select(rows, ["a", "b", "c"], ask="score")
    with pytest.raises(ValueError, match="several records"):
        rr.select(rows, ["a", "b"])
    with pytest.raises(ValueError, match="mix"):
        rr.select([record("a"), record("b", model="other")], ["a", "b"])


# ------------------------------------------------------------------ the analysis


@pytest.fixture(scope="module")
def world():
    """120 queries with all eight candidates: after an error `verifier` is right, otherwise `alone`."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(synthetic, "CANDIDATES", CANDIDATES)
        costs = dict.fromkeys(CANDIDATES, 1000)
        step1, episodes = synthetic.make_runs(120, seed=3, costs=costs, benchmark="musique")
    return build_outcomes(step1, episodes)


def reads_of(outcomes, sees_step1: bool) -> routers.Reads:
    """A model that names the right candidate when it sees the error, with some noise of its own.

    Its calls are free, because every candidate here costs exactly B* and leaves no room to pay for one.
    """
    rng = np.random.default_rng(int(sees_step1))
    logits = rng.normal(0, 0.3, (len(outcomes), 8))
    if sees_step1:
        error = np.array([r.flags["tool_error"] for r in outcomes.step1])
        logits[error, CANDIDATES.index("verifier")] += 3
        logits[~error, CANDIDATES.index("alone")] += 3
    logs = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    return routers.Reads(logs, np.zeros(len(outcomes)))


def test_a_model_that_reads_the_error_is_found(world):
    r = an.analyze(world, reads_of(world, False), reads_of(world, True), s=FAST, n_shuffles=19)
    assert r["delta_info"]["point"] > 0.2
    assert r["shuffled_step1"]["p"] == 0.05
    assert r["decision"]["verdict"] == "supported"
    assert r["reading"].startswith("step 1 helps when a language model reads it")
    assert r["first_choice"]["delta_skill"]["ci90"][0] > 0
    assert "verdict: supported" in an.format_report(r)


def test_a_model_that_ignores_step_1_is_a_null_only_with_a_control(world):
    blind, also_blind = reads_of(world, False), reads_of(world, False)
    r = an.analyze(world, blind, also_blind, control_passed=True, s=FAST, n_shuffles=2)
    assert r["delta_info"]["point"] == 0 and r["decision"]["verdict"] == "null_bound"
    assert r["first_choice"]["changed_by_step1"] == 0
    r = an.analyze(world, blind, also_blind, control_passed=None, s=FAST, n_shuffles=2)
    assert r["decision"]["verdict"] == "inconclusive"


def test_the_call_is_charged_even_when_a_router_falls_back(world):
    allowance = routers.h1_allowance(world, FAST)
    x = query_features(world.step1)
    free = routers.route(world, x, 0.0, allowance, FAST, headroom=0.0)
    charged = routers.route(world, x, np.full(len(world), 50.0), allowance, FAST, headroom=0.0)
    assert free.cost.mean() == pytest.approx(1000) and charged.cost.mean() == pytest.approx(1050)
    assert charged.cost.mean() > allowance.mean  # so this one would fail the spend rule


def test_the_query_only_router_is_h1s(world):
    """Same folds, same B*, same choices as H1's own code."""
    allowance = routers.h1_allowance(world, FAST)
    x = query_features(world.step1)
    ours = routers.route(world, x, 0.0, allowance, FAST, headroom=0.0).runs[0]
    theirs = run_router(world, x, allowance.folds[0], allowance.budgets[0], FAST)
    assert ours.choice.tolist() == theirs.choice.tolist()


def test_null_scores_keep_the_spread_and_lose_the_link(world):
    rng = np.random.default_rng(0)
    without = rng.normal(size=(5000, 8))
    seen = 0.5 * without + rng.normal(size=(5000, 8))
    null = routers.null_scores(without, seen, rng)
    assert null.var(axis=0) == pytest.approx(seen.var(axis=0), rel=0.05)
    own = seen - 0.5 * without
    assert abs(np.corrcoef(null[:, 0], own[:, 0])[0, 1]) < 0.05  # what step 1 added is gone
    assert np.corrcoef(null[:, 0], without[:, 0])[0, 1] == pytest.approx(0.447, abs=0.05)  # the rest is not


def test_skill_is_zero_for_a_constant_pick_and_matches_the_bootstrap(world):
    weights = an.group_weights(world.groups, 50, seed=0)
    constant = np.full(len(world), 3)
    assert np.allclose(an.skill(world, constant, weights), 0)
    right = np.array([3 if r.flags["tool_error"] else 0 for r in world.step1])
    assert (an.skill(world, right, weights) > 0.2).all()
    # the weights are bootstrap_mean's own draws
    values = world.acc[:, 0]
    means = weights @ values / weights.sum(axis=1)
    lo, hi = np.percentile(means, [5, 95])
    s = Settings(n_boot=50, seed=0)
    assert routers.compare(world, values, np.zeros(len(values)), s)["ci90"] == pytest.approx([lo, hi])


def test_a_gain_that_fails_the_shuffle_test_is_never_a_null():
    delta = {"point": 0.01, "lower95_one_sided": 0.005, "ci90": [0.005, 0.015]}
    assert an.judge(delta, True, True, {"passed": True})["verdict"] == "supported"
    failed = an.judge(delta, True, True, {"passed": False})
    assert failed["verdict"] == "inconclusive" and not failed["null_bound"]


@pytest.mark.parametrize(
    "verdict, fallback, not_above, expected",
    [
        ("supported", 0.0, [], "step 1 helps"),
        ("supported", 0.0, ["random_dag"], "not clearly above random_dag"),
        ("supported", 0.6, [], "fell back in most folds"),
        ("null_bound", 0.5, [], "no gain found"),
        ("null_bound", 0.6, [], "null, but mostly because"),
        ("inconclusive", 0.0, [], "not settled"),
    ],
)
def test_reading_follows_the_document(verdict, fallback, not_above, expected):
    assert expected in an.reading({"verdict": verdict}, fallback, not_above)


def test_a_written_reply_without_an_answer_counts_as_alone():
    base = rr.ReadRecord("musique", "q", 0, "m", "h", "write", True, False, "", None, Tokens(), False)
    choice, missing = an.written_choice([replace(base, text="Answer: 4"), replace(base, text="No idea")])
    assert choice.tolist() == [3, CANDIDATES.index("alone")] and missing == 1


# ------------------------------------------------------------------ the control


def control_data(world, reads_errors: bool) -> control.ControlData:
    """The error is put into a random half; a model that reads it moves its scores, another does not."""
    ids = list(world.query_ids)
    edited_ids = sorted(np.random.default_rng(5).choice(ids, len(ids) // 2, replace=False), key=ids.index)
    plain, real = reads_of(world, False), reads_of(world, False)
    logits = real.logprobs[np.isin(world.query_ids, edited_ids)].copy()
    if reads_errors:
        logits[:, CANDIDATES.index("critic")] += 4
    logs = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    edited = routers.Reads(logs, np.zeros(len(edited_ids)))
    marked, with_step1 = control.show_errors(world, real, edited, edited_ids)
    assert [r.query_id for r in marked.step1 if r.fault_injected] == edited_ids
    return control.ControlData(marked, plain, with_step1, routers.h1_allowance(world, FAST), FAST)


def draws_of(data, kind: str) -> list[dict]:
    # 0.9: in this small synthetic world the plant must be large to matter
    return control.run_worlds(data, [(kind, 0.9, i) for i in range(4)], workers=1)


def test_control_finds_a_model_that_reads_the_error(world):
    data = control_data(world, reads_errors=True)
    planted, null = draws_of(data, "planted"), draws_of(data, "null")
    assert all(d["supported"] for d in planted)
    # Not the count of false alarms: with so few queries and one split, the interval is too narrow for that.
    assert np.mean([d["delta"] for d in null]) < np.mean([d["delta"] for d in planted]) / 3


def test_control_does_not_find_a_model_that_ignores_step_1(world):
    assert not any(d["supported"] for d in draws_of(control_data(world, reads_errors=False), "planted"))


def test_control_wants_the_error_in_half(world):
    reads = reads_of(world, False)
    with pytest.raises(ValueError, match="half"):
        control.show_errors(world, reads, reads, list(world.query_ids))


def test_control_verdict_uses_the_documents_limits():
    def draws(found: int, false_alarms: int):
        rows = []
        for kind, loss, draw in control.all_jobs():
            limit = {"planted": found, "null": false_alarms, "power": 0}[kind]
            rows.append({"kind": kind, "loss": loss, "draw": draw, "value": 0.07, "delta": 0.0,
                         "spend_ok": True, "supported": draw < limit})  # fmt: skip
        return rows

    assert len(control.all_jobs()) == 320
    assert control.judge(draws(16, 12))["passed"]
    assert not control.judge(draws(15, 0))["passed"]
    assert not control.judge(draws(20, 13))["passed"]


def test_analysis_refuses_a_failed_or_foreign_control(tmp_path):
    path = tmp_path / "control.json"
    good = {"model": "m", "prompt_hash": "h", "settings": vars(Settings()), "passed": True, "draws": []}
    path.write_text(json.dumps(good))
    assert "draws" not in an.load_control(str(path), "m", "h", Settings())
    with pytest.raises(SystemExit, match="tested"):
        an.load_control(str(path), "other", "h", Settings())
    path.write_text(json.dumps(good | {"passed": False}))
    with pytest.raises(SystemExit, match="control failed"):
        an.load_control(str(path), "m", "h", Settings())


def test_from_saved_runs_to_the_report(tmp_path, monkeypatch, capsys):
    """The commands in the document, in order, with a fake model and few draws."""
    monkeypatch.setattr(synthetic, "CANDIDATES", CANDIDATES)
    costs = dict.fromkeys(CANDIDATES, 1000)
    step1, episodes = synthetic.make_runs(60, seed=3, costs=costs, benchmark="musique")
    for record in step1:
        append(tmp_path / "step1.jsonl", record)
    for record in episodes:
        append(tmp_path / "episodes.jsonl", record)
    cfg = config(tmp_path)
    asyncio.run(run.run_calls(run.plan_calls(cfg, "eval", "musique", step1), FakeLLM(reader), cfg))

    jobs = [("planted", 0.35, 0), ("null", 0.35, 0), ("power", 0.25, 0), ("power", 0.18, 0)]
    monkeypatch.setattr(control, "all_jobs", lambda: jobs)
    monkeypatch.setattr(control, "Settings", lambda: FAST)
    monkeypatch.setattr(an, "Settings", lambda: FAST)
    monkeypatch.setattr(an, "N_SHUFFLES", 2)
    runs = ["--step1", str(tmp_path / "step1.jsonl"), "--episodes", str(tmp_path / "episodes.jsonl")]
    runs += ["--reads", str(tmp_path / "musique.jsonl"), "--workers", "1"]
    edited, out = str(tmp_path / "control_musique.jsonl"), tmp_path / "control.json"
    control.main([*runs, "--control-reads", edited, "--out", str(out)])
    assert "control passed: False" in capsys.readouterr().out  # one planted draw cannot give 16

    command = [*runs, "--control", str(out), "--out", str(tmp_path / "musique.json")]
    with pytest.raises(SystemExit, match="control failed"):
        an.main(command)
    out.write_text(json.dumps(json.loads(out.read_text()) | {"passed": True}))
    an.main(command)
    assert "write_first" in capsys.readouterr().out
    result = json.loads((tmp_path / "musique.json").read_text())
    assert result["model"] == "fake" and result["write_first"]["delta"]["point"] > 0.2
    assert result["write_first"]["replies_without_answer"] == {"without": 0, "with": 0}
