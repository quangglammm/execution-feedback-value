"""Smoke test: run a few queries end to end against the configured endpoint, then sanity-check the records.

    uv run python scripts/smoke.py --config configs/smoke_workbench.yaml -n 10

Runs the first N queries of the config with all eight candidates, R = 1 seed, on both arms: branched from
the shared step 1, and native (from scratch). Except on MuSiQue, a third of the queries get the positive
control's injected error in step 1. Everything goes into a fresh folder (default
results/smoke/<benchmark>-<time>), then PASS/FAIL lines are printed and also saved there as smoke.log. Exit
code is 1 if any check fails. Use it before a long run: that run is only worth starting if this is clean.

All model calls go through a thin `UsageTap` that remembers every reply as the server reported it, so
the ledger in the records can be compared with an independent count. `run_smoke` takes the model as an
argument, so tests inject a FakeLLM instead of an endpoint.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from feedback_value import records
from feedback_value.h1 import run as h1
from feedback_value.records import ARMS, CANDIDATES, Tokens
from feedback_value.runtime.agent import rebuild_state
from feedback_value.runtime.envs import musique
from feedback_value.runtime.envs.base import Benchmark
from feedback_value.runtime.faults import FAULT_MESSAGE, pick_fault_queries
from feedback_value.runtime.llm import LLM, Reply
from feedback_value.runtime.prompts import QA_ANSWER_FORMAT

TRUNCATION_TARGET = 0.005  # the plan's per-arm limit on calls that hit the max_tokens guard
THINKING_TARGET = 0.01  # share of the output that may be thinking when the config turns thinking off


# ------------------------------------------------------------------ watching the model


@dataclass
class UsageTap:
    """Wraps the model; keeps what every call cost and how it ended, exactly as the server said."""

    inner: LLM
    replies: list[Reply] = field(default_factory=list)
    prompt_chars: list[int] = field(default_factory=list)  # size of each prompt, for a plausibility check
    own_limit: list[bool] = field(default_factory=list)  # did the call ask for its own max_tokens?
    after_tool: list[bool] = field(default_factory=list)  # did the prompt end in a tool result?
    errors: list[str] = field(default_factory=list)

    async def chat(
        self,
        messages: list[dict],
        *,
        seed: int,
        tools: list[dict] | None = None,
        logprobs: bool = False,
        max_tokens: int | None = None,
    ) -> Reply:
        try:
            reply = await self.inner.chat(
                messages, seed=seed, tools=tools, logprobs=logprobs, max_tokens=max_tokens
            )
        except Exception as e:
            self.errors.append(f"{type(e).__name__}: {e}")
            raise
        self.replies.append(reply)
        self.own_limit.append(max_tokens is not None)
        self.after_tool.append(messages[-1]["role"] == "tool")
        self.prompt_chars.append(len(json.dumps(messages)) + len(json.dumps(tools or [])))
        return reply

    @property
    def tokens(self) -> Tokens:
        return sum((r.tokens for r in self.replies), Tokens())


# ------------------------------------------------------------------ the run


def smoke_config(cfg: dict, n: int, outdir: Path) -> dict:
    """The config as the smoke test runs it: N queries, both arms, all candidates, R = 1, own folder."""
    stem = cfg["benchmark"]
    output = {
        "step1": str(outdir / f"{stem}.step1.jsonl"),
        "episodes": str(outdir / f"{stem}.episodes.jsonl"),
        "transcripts": str(outdir / f"{stem}.transcripts.jsonl"),
        "retrieval_cache": str(outdir / f"{stem}.retrieval_cache.jsonl")
        if cfg["benchmark"] == "musique"
        else None,
    }
    return cfg | {
        "limit": n,
        "query_ids_file": None,
        "arms": list(ARMS),
        "candidates": list(CANDIDATES),
        "seeds": 1,
        "step1_seeds": 1,
        "native_seeds": 1,
        # the positive control runs on WorkBench only, so MuSiQue never has injected errors
        "fault_injection": {"n_queries": 0 if cfg["benchmark"] == "musique" else n, "fraction": 1 / 3},
        "output": output,
    }


def run_smoke(cfg: dict, n: int, llm: LLM, outdir: Path, benchmark: Benchmark | None = None) -> bool:
    """Run N queries through `llm`, check the records, print PASS/FAIL lines. True iff all pass."""
    cfg = smoke_config(cfg, n, outdir)
    benchmark = benchmark or h1.build_benchmark(cfg)
    queries = benchmark.queries[:n]
    benchmark = Benchmark(benchmark.name, queries, benchmark.make_env)

    tap, failures = UsageTap(llm), []
    original_log_failure = h1.log_failure
    h1.log_failure = lambda what, error: (
        failures.append(f"{what}: {error!r}"),
        original_log_failure(what, error),
    )
    started = time.time()
    try:
        asyncio.run(h1.run_h1(cfg, benchmark, tap))
    finally:
        h1.log_failure = original_log_failure
    print(f"\nran {len(queries)} queries in {time.time() - started:.0f}s, {len(tap.replies)} model calls\n")

    try:
        step1s = list(records.read_step1(cfg["output"]["step1"]))
        episodes = list(records.read_episodes(cfg["output"]["episodes"]))
    except Exception as e:  # a line that does not parse is the failure this check exists to find
        return report(False, "every record parses", f"{type(e).__name__}: {e}")
    cache = cfg["output"]["retrieval_cache"]
    checks = [
        check_records_parse(cfg, queries, step1s, episodes),
        check_token_arithmetic(cfg, step1s, episodes),
        check_branched_include_step1(step1s, episodes),
        check_injected_errors(cfg, queries, step1s, episodes),
        check_ledger_matches_server(step1s, episodes, tap),
        check_usage_is_plausible(tap),
        check_truncation(episodes, tap),
        check_thinking_is_off(cfg, tap),
        check_uncertainty_signals(cfg, step1s),
        check_step1_replays(benchmark, cfg, step1s),
        *(
            [check_cache_replay(cache, benchmark), check_answers_do_not_copy_the_prompt(episodes)]
            if cfg["benchmark"] == "musique"
            else []
        ),
        check_no_exceptions(failures, tap),
    ]
    note_retries(llm)
    summarize(episodes)
    return all(checks)


# ------------------------------------------------------------------ the checks


def report(ok: bool, what: str, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"   [{detail}]" if detail else ""))
    return ok


def check_records_parse(cfg: dict, queries, step1s, episodes) -> bool:
    """Both files read back, one step-1 record per query, one episode per (query, arm, candidate)."""
    cells = {(e.query_id, e.arm, e.candidate) for e in episodes}
    want = {(q.id, arm, c) for q in queries for arm in cfg["arms"] for c in cfg["candidates"]}
    ok = len(step1s) == len(queries) and cells == want and len(episodes) == len(want)
    return report(
        ok,
        "every record parses and every (query, arm, candidate) cell is present",
        f"{len(step1s)} step-1 records, {len(episodes)} episodes, missing {len(want - cells)}",
    )


def check_token_arithmetic(cfg: dict, step1s, episodes) -> bool:
    """On disk, total = input + output; cached is part of input and thinking is part of output."""
    paths = [cfg["output"]["step1"], cfg["output"]["episodes"]]
    bad = 0
    for path in paths:
        for line in Path(path).read_text().splitlines():
            t = json.loads(line)["tokens"]
            bad += not (
                t["total"] == t["input"] + t["output"]
                and t["cached"] <= t["input"]
                and t["thinking"] <= t["output"]
            )
    return report(
        bad == 0, "token totals = input + output (cached within input, thinking within output)", f"{bad} bad"
    )


def check_branched_include_step1(step1s, episodes) -> bool:
    """A branched episode's cost contains the shared step 1 (otherwise branching looks free)."""
    first = {(s.query_id, s.step1_seed): s.tokens for s in step1s}
    bad = [
        e.query_id
        for e in episodes
        if e.arm == "branch"
        and not (
            e.tokens.input >= first[(e.query_id, e.step1_seed)].input
            and e.tokens.output >= first[(e.query_id, e.step1_seed)].output
            and e.n_calls >= 1
        )
    ]
    return report(
        not bad, "branched episodes include the step-1 tokens", f"{len(bad)} episodes below their step 1"
    )


def check_injected_errors(cfg: dict, queries, step1s, episodes) -> bool:
    """The chosen queries, and no others, saw the injected error in step 1; their branched episodes say so,
    and native episodes, which have no shared step 1, never do."""
    fault = cfg["fault_injection"]
    chosen = pick_fault_queries([q.id for q in queries], fault["n_queries"], fault.get("fraction", 0.5))
    saw_error = {s.query_id for s in step1s if s.fault_injected and s.observation == FAULT_MESSAGE}
    marked = {s.query_id for s in step1s if s.fault_injected}
    # a step 1 that called no tool has nothing to replace
    expected = chosen - {s.query_id for s in step1s if s.tool_name is None}
    bad = [e for e in episodes if e.fault_injected != (e.arm == "branch" and e.query_id in marked)]
    return report(
        saw_error == marked == expected and not bad,
        "injected errors reached exactly the chosen step 1s",
        f"{len(marked)} of {len(expected)} expected, {len(bad)} episodes mislabelled",
    )


def side_call_tokens(step1s) -> Tokens:
    """The probe and the P(True) call are paid by the run but are in no episode (see runtime/telemetry.py)."""
    paid = (getattr(s, name, None) or Tokens() for s in step1s for name in records.SIDE_CALL_TOKENS)
    return sum(paid, Tokens())


def check_ledger_matches_server(step1s, episodes, tap: UsageTap) -> bool:
    """Everything the records charged (each step 1 once, each continuation, the probes) equals what the
    server reported call by call. A difference means double counting or a call outside the ledger."""
    first = {(s.query_id, s.step1_seed): s.tokens for s in step1s}
    charged = sum((s.tokens for s in step1s), Tokens()) + side_call_tokens(step1s)
    for e in episodes:
        own = e.tokens
        s1 = first[(e.query_id, e.step1_seed)] if e.arm == "branch" else Tokens()
        charged += Tokens(
            own.input - s1.input, own.cached - s1.cached, own.output - s1.output, own.thinking - s1.thinking
        )
    served = tap.tokens
    ok = (charged.input, charged.output) == (served.input, served.output)
    return report(
        ok,
        "ledger totals agree with the server's usage",
        f"ledger in/out {charged.input}/{charged.output}, server {served.input}/{served.output}, "
        f"cached {served.cached}, thinking {served.thinking}",
    )


def check_usage_is_plausible(tap: UsageTap) -> bool:
    """The server's numbers are nonzero and look like text: roughly 1.5-12 characters per prompt token,
    cached within the prompt, output at least one token."""
    bad = []
    for reply, chars in zip(tap.replies, tap.prompt_chars, strict=True):
        t = reply.tokens
        if not (
            t.input > 0 and t.output > 0 and t.cached <= t.input and chars / 12 <= t.input <= chars / 1.5
        ):
            bad.append((t.input, t.output, chars))
    ok = bool(tap.replies) and not bad
    return report(
        ok,
        "server usage is nonzero and plausible",
        f"{len(bad)} of {len(tap.replies)} calls odd, e.g. {bad[:2]}",
    )


def check_truncation(episodes, tap: UsageTap) -> bool:
    """Fewer than 0.5% of calls may hit the max_tokens guard (counting the probe too). A call that asked for
    its own max_tokens (P(True) asks for one token) always ends "length" and is not a runaway: left out."""
    guarded = [r for r, own in zip(tap.replies, tap.own_limit, strict=True) if not own]
    cut = sum(r.finish_reason == "length" for r in guarded)
    rate = cut / max(1, len(guarded))
    recorded = sum(e.truncated_calls for e in episodes)
    return report(
        rate < TRUNCATION_TARGET,
        "truncated-call rate under 0.5%",
        f"{cut}/{len(guarded)} = {rate:.4f}; {recorded} in episode records",
    )


def check_thinking_is_off(cfg: dict, tap: UsageTap) -> bool:
    """With thinking off, under 1% of the output may be thinking. A model can think anyway (Gemma did in its
    first smoke test): we pay for those tokens, but their text is in no record."""
    if cfg["model"].get("thinking", False):
        print("NOTE  thinking is on, so thinking tokens are expected")
        return True
    thought = [after for r, after in zip(tap.replies, tap.after_tool, strict=True) if r.tokens.thinking]
    share = tap.tokens.thinking / max(1, tap.tokens.output)
    after_tool = sum(thought)
    return report(
        share < THINKING_TARGET,
        "thinking is really off (under 1% of the output)",
        f"{share:.1%} of the output, in {len(thought)} of {len(tap.replies)} calls: "
        f"{len(thought) - after_tool} at the start of a turn, {after_tool} after a tool result",
    )


def check_uncertainty_signals(cfg: dict, step1s) -> bool:
    """When the run asked for logprobs and ran the probe: every step 1 saved its token logprobs, and the
    P(True) call gave a number for at least half of them. Otherwise there is nothing to check."""
    if not (cfg["model"].get("logprobs", 0) > 0 and cfg.get("telemetry", {}).get("probe", True)):
        print("NOTE  logprobs not requested or probe off, so token logprobs and P(True) are not checked")
        return True
    with_logprobs = sum(s.token_logprobs is not None for s in step1s)
    with_p_true = sum(s.p_true is not None for s in step1s)
    return report(
        with_logprobs == len(step1s) and 2 * with_p_true >= len(step1s),
        "step 1 saved token logprobs, and P(True) is present on at least half",
        f"token_logprobs {with_logprobs}/{len(step1s)}, p_true {with_p_true}/{len(step1s)}",
    )


def check_step1_replays(benchmark: Benchmark, cfg: dict, step1s) -> bool:
    """Replaying each saved step 1 on a fresh environment gives the same observation. This is what
    lets a resumed run rebuild s1, so it must hold for the real tools and the retrieval cache."""
    by_id = {q.id: q for q in benchmark.queries}
    bad = []
    for s in step1s:
        try:
            rebuild_state(
                by_id[s.query_id],
                benchmark.make_env(by_id[s.query_id]),
                s,
                max_tool_chars=cfg["max_tool_chars"],
            )
        except Exception as e:
            bad.append(f"{s.query_id}: {type(e).__name__}")
    return report(not bad, "step 1 replays to the same observation", f"{len(bad)} failed {bad[:2]}")


def check_cache_replay(cache_path: str, benchmark: Benchmark) -> bool:
    """MuSiQue: every cached search comes back identical from a fresh cache, and equals a recomputation."""
    fresh = musique.RetrievalCache(cache_path)
    by_id = {q.id: benchmark.make_env(q) for q in benchmark.queries}
    bad = 0
    for (qid, query), ids in fresh.results.items():
        index = by_id[qid].index  # type: ignore[attr-defined]
        bad += not (fresh.search(qid, query, index) == ids == index.search(query))
    return report(
        bad == 0 and bool(fresh.results),
        "MuSiQue retrieval cache replays identical results",
        f"{len(fresh.results)} searches, {bad} differ",
    )


def copies_the_prompt(answer: str) -> bool:
    """Does this answer repeat the answer rule instead of just answering? Either a second "answer is",
    the <answer> placeholder, or any four words in a row from the rule."""
    if re.search(r"answer is\b|answer>", answer, re.IGNORECASE):
        return True
    words, rule = musique.tokenize(answer), f" {' '.join(musique.tokenize(QA_ANSWER_FORMAT))} "
    return any(f" {' '.join(words[i : i + 4])} " in rule for i in range(len(words) - 3))


def check_answers_do_not_copy_the_prompt(episodes) -> bool:
    """MuSiQue is scored by exact match, so wording copied from the prompt makes right answers wrong."""
    bad = [(e.query_id, e.candidate, e.answer) for e in episodes if copies_the_prompt(e.answer or "")]
    return report(not bad, "no final answer copies the prompt", f"{len(bad)} of {len(episodes)} {bad[:2]}")


def check_no_exceptions(failures: list[str], tap: UsageTap) -> bool:
    return report(
        not failures and not tap.errors,
        "no exceptions logged",
        f"{len(failures)} failed episodes/steps, {len(tap.errors)} failed calls; "
        f"{(failures + tap.errors)[:2]}",
    )


def note_retries(llm: LLM) -> None:
    """Not a check: a retried call that then worked is fine, but many of them mean a shaky connection."""
    errors = getattr(llm, "retry_errors", [])
    print(f"NOTE  {len(errors)} retried attempts" + (f"   [e.g. {errors[:2]}]" if errors else ""))


def summarize(episodes) -> None:
    """Not a check: a first look at accuracy and cost per candidate, separately for each kind of run."""
    kinds = {
        "branch": [e for e in episodes if e.arm == "branch" and not e.fault_injected],
        "branch, injected error": [e for e in episodes if e.arm == "branch" and e.fault_injected],
        "native": [e for e in episodes if e.arm == "native"],
    }
    for kind, runs in kinds.items():
        if not runs:
            continue
        print(f"\n{kind:22} episodes  correct  mean tokens")
        for c in CANDIDATES:
            eps = [e for e in runs if e.candidate == c]
            if eps:
                print(
                    f"  {c:20} {len(eps):8} {sum(e.correct for e in eps):8}"
                    f" {sum(e.tokens.total for e in eps) / len(eps):12.0f}"
                )
    print()


class Tee:
    """A text stream that writes to several streams at once: the terminal and the log file."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()  # so the log is complete even if the run is interrupted
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def logged_to(path: Path):
    """Copy everything printed (stdout and stderr, so failures too) to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("a") as log,
        contextlib.redirect_stdout(Tee(sys.stdout, log)),
        contextlib.redirect_stderr(Tee(sys.stderr, log)),
    ):
        yield


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="e.g. configs/smoke_workbench.yaml")
    parser.add_argument("-n", type=int, default=10, help="number of queries")
    parser.add_argument("--outdir", help="default: results/smoke/<benchmark>-<time>")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    outdir = Path(args.outdir or f"results/smoke/{cfg['benchmark']}-{time.strftime('%Y%m%d-%H%M%S')}")
    with logged_to(outdir / "smoke.log"):
        print(
            f"smoke test: {cfg['benchmark']}, {args.n} queries, model {cfg['model']['name']} at "
            f"{cfg['model'].get('base_url')}, concurrency {cfg['model'].get('concurrency')}"
        )
        ok = run_smoke(cfg, args.n, h1.build_llm(cfg["model"]), outdir)
        print(f"records and smoke.log in {outdir}")
        print("SMOKE " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
