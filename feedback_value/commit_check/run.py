"""Resumable runner for the commit-check experiment (docs/commit-check-spec.md).

    python -m feedback_value.commit_check.run --config configs/commit_check_dev_4b.yaml

Per query and pause seed:
  1. Run the single agent until its first reply containing a write; hold that reply (PauseRecord).
  2. If it never writes, record reached_write=False and skip the 7 branch cells.
  3. Otherwise, for each continuation seed, run the 7 cells:
     A (undo=False, True), B (undo=False, True), C (undo=False, True), D (undo=False).
     B and C reuse A's run on PASS, and share the identical read-only review across undo=False/True.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from feedback_value.commit_check import records as cc_records
from feedback_value.commit_check.branches import (
    PauseBundle,
    apply_held_reply,
    rebuild_pause,
    reuse_a_after_pass,
    run_branch_a,
    run_branch_b_after_fail,
    run_branch_c_after_fail,
    run_branch_d,
    run_review,
    run_until_pause,
)
from feedback_value.h1.run import build_benchmark, build_llm
from feedback_value.runtime.continuations import Params
from feedback_value.runtime.envs.base import Benchmark, Query
from feedback_value.runtime.llm import LLM

CellKey = tuple[str, int, str, bool, int]  # (query_id, pause_seed, branch, undo, cont_seed)
ALL_CELLS: tuple[tuple[str, bool], ...] = (
    ("A", False),
    ("A", True),
    ("B", False),
    ("B", True),
    ("C", False),
    ("C", True),
    ("D", False),
)


def cell_key(ep: cc_records.CommitEpisodeRecord) -> CellKey:
    return (ep.query_id, ep.pause_seed, ep.branch, ep.undo, ep.cont_seed)


def save_transcript(path: str | Path, ep: cc_records.CommitEpisodeRecord, chats: list[dict]) -> None:
    keys = ("query_id", "pause_seed", "branch", "undo", "cont_seed", "correct", "review_failed", "reused_a")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as f:
        f.write(json.dumps({k: getattr(ep, k) for k in keys} | {"chats": chats}) + "\n")


@dataclass
class CommitRun:
    cfg: dict
    benchmark: Benchmark
    llm: LLM
    params: Params
    saved_pauses: dict[tuple[str, int], cc_records.PauseRecord]
    saved_episodes: dict[CellKey, cc_records.CommitEpisodeRecord]

    @property
    def pauses_path(self) -> str:
        return self.cfg["output"]["pauses"]

    @property
    def episodes_path(self) -> str:
        return self.cfg["output"]["episodes"]

    @property
    def transcripts_path(self) -> str | None:
        return self.cfg["output"].get("transcripts")


def make_run(cfg: dict, benchmark: Benchmark, llm: LLM) -> CommitRun:
    params = Params(
        **cfg.get("candidate_params", {}),
        max_turns=cfg.get("max_turns", 12),
        max_tool_chars=cfg.get("max_tool_chars", 2000),
    )
    saved_pauses = {
        (p.query_id, p.pause_seed): p for p in cc_records.read_pauses(cfg["output"]["pauses"])
    }
    saved_episodes = {
        cell_key(e): e for e in cc_records.read_episodes(cfg["output"]["episodes"])
    }
    return CommitRun(cfg, benchmark, llm, params, saved_pauses, saved_episodes)


def _record_episode(run: CommitRun, ep: cc_records.CommitEpisodeRecord, chats: list[dict] | None) -> None:
    cc_records.append(run.episodes_path, ep)
    run.saved_episodes[cell_key(ep)] = ep
    if run.transcripts_path and chats is not None:
        save_transcript(run.transcripts_path, ep, chats)


async def _run_cont_seed(run: CommitRun, bundle: PauseBundle, cont_seed: int) -> None:
    """Run all missing cells among A/B/C (undo False/True) and D (undo False) for one cont_seed."""
    qid, pseed = bundle.record.query_id, bundle.record.pause_seed
    missing = {
        (branch, undo)
        for branch, undo in ALL_CELLS
        if (qid, pseed, branch, undo, cont_seed) not in run.saved_episodes
    }
    if not missing:
        return

    # 1. Ensure A(False) and A(True) exist if needed directly or for B/C PASS reuse
    a_records: dict[bool, cc_records.CommitEpisodeRecord] = {}
    a_tasks = []
    for undo in (False, True):
        key = (qid, pseed, "A", undo, cont_seed)
        if key in run.saved_episodes:
            a_records[undo] = run.saved_episodes[key]
        elif ("A", undo) in missing or ("B", undo) in missing or ("C", undo) in missing:
            a_tasks.append((undo, run_branch_a(bundle, run.llm, cont_seed, run.params, undo=undo)))

    if a_tasks:
        results = await asyncio.gather(*(coro for _, coro in a_tasks))
        for (undo, _), (ep, chats) in zip(a_tasks, results, strict=True):
            a_records[undo] = ep
            if ("A", undo) in missing:
                _record_episode(run, ep, chats)

    # 2. Run B, C, D in parallel where missing
    async def do_b() -> None:
        need_u = [u for u in (False, True) if ("B", u) in missing]
        if not need_u:
            return
        assert bundle.held_reply is not None
        review = await run_review(
            bundle.pre_pause_state,
            bundle.pre_pause_state.env,
            bundle.held_reply,
            tool_results=None,
            llm=run.llm,
            cont_seed=cont_seed,
            params=run.params,
        )
        if not review.failed:
            for u in need_u:
                ep = reuse_a_after_pass("B", a_records[u], review, bundle.record)
                _record_episode(run, ep, review.chats)
        else:
            res = await asyncio.gather(
                *(
                    run_branch_b_after_fail(bundle, review, run.llm, cont_seed, run.params, undo=u)
                    for u in need_u
                )
            )
            for ep, chats in res:
                _record_episode(run, ep, chats)

    async def do_c() -> None:
        need_u = [u for u in (False, True) if ("C", u) in missing]
        if not need_u:
            return
        assert bundle.held_reply is not None
        post_state, tool_results = apply_held_reply(
            bundle.pre_pause_state,
            bundle.held_reply,
            max_tool_chars=run.params.max_tool_chars,
            undo_enabled=False,
        )
        review = await run_review(
            bundle.pre_pause_state,
            post_state.env,
            bundle.held_reply,
            tool_results=tool_results,
            llm=run.llm,
            cont_seed=cont_seed,
            params=run.params,
        )
        if not review.failed:
            for u in need_u:
                ep = reuse_a_after_pass("C", a_records[u], review, bundle.record)
                _record_episode(run, ep, review.chats)
        else:
            res = await asyncio.gather(
                *(
                    run_branch_c_after_fail(
                        bundle, post_state, review, run.llm, cont_seed, run.params, undo=u
                    )
                    for u in need_u
                )
            )
            for ep, chats in res:
                _record_episode(run, ep, chats)

    async def do_d() -> None:
        if ("D", False) not in missing:
            return
        ep, chats = await run_branch_d(bundle, run.llm, cont_seed, run.params)
        _record_episode(run, ep, chats)

    await asyncio.gather(do_b(), do_c(), do_d())


async def run_pause_group(run: CommitRun, query: Query, pause_seed: int) -> None:
    cont_seeds = range(run.cfg.get("cont_seeds", 2))
    saved = run.saved_pauses.get((query.id, pause_seed))
    if saved is not None and not saved.reached_write:
        return
    if saved is not None and all(
        (query.id, pause_seed, b, u, cs) in run.saved_episodes
        for b, u in ALL_CELLS
        for cs in cont_seeds
    ):
        return

    try:
        if saved is not None:
            bundle = rebuild_pause(
                query, run.benchmark.make_env(query), saved, max_tool_chars=run.params.max_tool_chars
            )
        else:
            bundle = await run_until_pause(
                query,
                run.benchmark.make_env(query),
                run.llm,
                pause_seed,
                benchmark=run.benchmark.name,
                params=run.params,
            )
            cc_records.append(run.pauses_path, bundle.record)
            run.saved_pauses[(query.id, pause_seed)] = bundle.record
    except Exception as e:
        print(f"FAILED pause {query.id} (seed {pause_seed}): {type(e).__name__}: {e}", file=sys.stderr)
        return

    if not bundle.record.reached_write:
        return

    async def one_seed(cs: int) -> None:
        try:
            await _run_cont_seed(run, bundle, cs)
        except Exception as e:
            print(
                f"FAILED commit_check {query.id} pause {pause_seed} cont {cs}: {type(e).__name__}: {e}",
                file=sys.stderr,
            )

    await asyncio.gather(*(one_seed(cs) for cs in cont_seeds))


async def run_commit_check(cfg: dict, benchmark: Benchmark, llm: LLM) -> None:
    run = make_run(cfg, benchmark, llm)
    jobs = [
        run_pause_group(run, query, pseed)
        for query in benchmark.queries
        for pseed in range(cfg.get("pause_seeds", 2))
    ]
    concurrency = cfg["model"].get("concurrency", 16)
    open_groups = asyncio.Semaphore(max(1, concurrency // 7))

    async def limited(job):
        async with open_groups:
            await job

    await asyncio.gather(*(limited(j) for j in jobs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="YAML config, e.g. configs/commit_check_dev_4b.yaml")
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    benchmark = build_benchmark(cfg)
    print(f"commit_check ({benchmark.name}): {len(benchmark.queries)} queries -> {cfg['output']['episodes']}")
    llm = build_llm(cfg["model"])
    asyncio.run(run_commit_check(cfg, benchmark, llm))
    print(
        f"{len(llm.retry_errors)} retried attempts"
        + (f", e.g. {llm.retry_errors[:2]}" if llm.retry_errors else "")
    )


if __name__ == "__main__":
    main()
