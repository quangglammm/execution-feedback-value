"""Asks the reading model about saved first steps. Runs no agents and needs no benchmark data.

    python -m feedback_value.llm_router.run --config configs/llm_router_4b.yaml --stage dev
    python -m feedback_value.llm_router.run --config configs/llm_router_4b.yaml --stage eval

  dev    Dev queries only. Checks that the model answers in the form we need, without looking at accuracy, and
         prints the hash of the prompt. Once the checks pass, that hash goes into the config and is committed.
  eval   The evaluation queries, and the control's calls: a random half of the MuSiQue queries again, with
         step 1's result replaced by an error message. Needs the hash of this prompt in the config.

A stopped run continues where it ended. A failed call is not recorded, so running again retries it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from feedback_value.h1.run import build_llm
from feedback_value.llm_router.prompt import build_messages, parse_answer, prompt_hash
from feedback_value.llm_router.records import ReadRecord, append, read
from feedback_value.llm_router.routers import NUMBERS, option_logprobs
from feedback_value.records import Step1Record, read_step1
from feedback_value.runtime.agent import Ledger
from feedback_value.runtime.faults import FAULT_MESSAGE, pick_fault_queries
from feedback_value.runtime.llm import LLM

DEV_SCORE_TOKENS = 5  # on dev the model may go on, to see whether it stops after the number
MIN_VALID, MIN_COMPLETE = 0.95, 0.90
CONTROL_BENCHMARK = "musique"


@dataclass(frozen=True)
class Call:
    step1: Step1Record
    ask: str
    sees_step1: bool
    path: Path
    max_tokens: int


def output_path(cfg: dict, name: str) -> Path:
    """dev_<benchmark>, <benchmark> or control_<benchmark>."""
    return Path(cfg["output_dir"]) / f"{name}.jsonl"


def load_step1(cfg: dict, stage: str, benchmark: str) -> list[Step1Record]:
    """The saved first steps of exactly the queries in the frozen split, or stop."""
    path = cfg["inputs"][stage][benchmark]
    records = list(read_step1(path))
    split = json.loads(Path(f"configs/splits/{benchmark}_{stage}.json").read_text())
    if sorted(r.query_id for r in records) != sorted(split):
        raise SystemExit(f"{path} does not hold each query of the {benchmark} {stage} split once")
    if any(r.fault_injected for r in records):
        raise SystemExit(f"{path} holds injected errors")
    return records


def with_error(record: Step1Record) -> Step1Record:
    """The same first step, but its tool call ended in H1's error message."""
    return replace(record, observation=FAULT_MESSAGE, fault_injected=True)


def plan_calls(cfg: dict, stage: str, benchmark: str, step1: list[Step1Record]) -> list[Call]:
    score_tokens = DEV_SCORE_TOKENS if stage == "dev" else 1
    path = output_path(cfg, f"dev_{benchmark}" if stage == "dev" else benchmark)
    calls = [Call(r, "score", sees, path, score_tokens) for r in step1 for sees in (False, True)]
    if cfg["write_first"]:
        calls += [
            Call(r, "write", sees, path, cfg["write_max_tokens"]) for r in step1 for sees in (False, True)
        ]
    if stage == "eval" and benchmark == CONTROL_BENCHMARK:
        ids = sorted(r.query_id for r in step1)
        half = pick_fault_queries(ids, len(ids), 0.5)
        control = output_path(cfg, f"control_{benchmark}")
        calls += [Call(with_error(r), "score", True, control, 1) for r in step1 if r.query_id in half]
    return calls


async def ask(call: Call, llm: LLM, cfg: dict, hash_: str) -> ReadRecord:
    r = call.step1
    messages = build_messages(
        r, ask=call.ask, sees_step1=call.sees_step1, preamble=cfg["preambles"][r.benchmark]
    )
    ledger = Ledger()
    scoring = call.ask == "score"
    reply = await ledger.chat(llm, messages, 0, None, logprobs=scoring, max_tokens=call.max_tokens)
    if scoring and not reply.token_logprobs:
        raise RuntimeError("the server returned no log-probabilities")
    return ReadRecord(
        benchmark=r.benchmark,
        query_id=r.query_id,
        step1_seed=r.step1_seed,
        model=cfg["model"]["name"],
        prompt_hash=hash_,
        ask=call.ask,
        sees_step1=call.sees_step1,
        fault_injected=r.fault_injected,
        text=reply.text,
        first_token=reply.token_logprobs[0][2] if scoring else None,
        tokens=ledger.tokens,
        cut_off=reply.finish_reason == "length",
    )


async def run_calls(calls: list[Call], llm: LLM, cfg: dict) -> int:
    """Make every call that has no record yet. Returns how many failed."""
    hash_ = prompt_hash(cfg["preambles"])
    done = {path: {r.key for r in read(path)} for path in {c.path for c in calls}}

    def key(c: Call) -> tuple:
        r = c.step1
        return (r.benchmark, r.query_id, r.step1_seed, cfg["model"]["name"], hash_, c.ask, c.sees_step1,
                r.fault_injected)  # fmt: skip

    async def one(c: Call) -> bool:
        try:
            append(c.path, await ask(c, llm, cfg, hash_))
            return True
        except Exception as e:
            print(f"FAILED {c.ask} {c.step1.query_id}: {type(e).__name__}: {e}", file=sys.stderr)
            return False

    todo = [c for c in calls if key(c) not in done[c.path]]
    print(f"{len(calls)} calls, {len(calls) - len(todo)} already there")
    return sum(not ok for ok in await asyncio.gather(*(one(c) for c in todo)))


# ------------------------------------------------------------------ the dev checks


def dev_checks(records: list[ReadRecord], expect_write: bool) -> dict[str, tuple[float, float]]:
    """{check: (share that passes, share needed)}. Says nothing about which option was picked."""
    scores = [r for r in records if r.ask == "score"]
    written = [r for r in records if r.ask == "write"]

    def share(ok: list[bool]) -> float:
        return sum(ok) / len(ok) if ok else 0.0

    checks = {
        "reply is a number from 1 to 8 and nothing else": (
            share([r.text.strip() in NUMBERS and not r.cut_off for r in scores]),
            MIN_VALID,
        ),
        "all eight numbers among the likely tokens": (
            share([option_logprobs(r.first_token)[1] == len(NUMBERS) for r in scores]),
            MIN_COMPLETE,
        ),
    }
    if expect_write:
        checks['"write first" ends in a valid answer line'] = (
            share([parse_answer(r.text) is not None for r in written]),
            MIN_VALID,
        )
    return checks


def report_dev(cfg: dict, benchmarks: list[str]) -> bool:
    hash_, passed = prompt_hash(cfg["preambles"]), True
    for benchmark in benchmarks:
        saved = read(output_path(cfg, f"dev_{benchmark}"))
        records = [r for r in saved if r.prompt_hash == hash_ and r.model == cfg["model"]["name"]]
        for name, (share, needed) in dev_checks(records, cfg["write_first"]).items():
            ok = share >= needed
            passed &= ok
            print(f"{'PASS' if ok else 'FAIL'}  {benchmark}: {name}: {share:.1%} (needs {needed:.0%})")
    print(f"prompt_hash: {hash_}")
    return passed


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["dev", "eval"], required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())

    hash_ = prompt_hash(cfg["preambles"])
    if args.stage == "eval" and cfg["prompt_hash"] != hash_:
        raise SystemExit(
            f"the config's prompt_hash is {cfg['prompt_hash']}, this prompt's is {hash_}. The prompt must "
            "pass the dev checks and be committed before the evaluation queries are sent (docs/llm-router.md)"
        )
    benchmarks = list(cfg["inputs"][args.stage])
    calls = [
        c for b in benchmarks for c in plan_calls(cfg, args.stage, b, load_step1(cfg, args.stage, b))
    ]  # fmt: skip
    llm = build_llm(cfg["model"])
    n_failed = asyncio.run(run_calls(calls, llm, cfg))
    print(f"{len(llm.retry_errors)} retried attempts, {n_failed} failed calls")
    ok = n_failed == 0
    if args.stage == "dev":
        ok &= report_dev(cfg, benchmarks)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
