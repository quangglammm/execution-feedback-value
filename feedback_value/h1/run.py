"""Run the H1 experiment: python -m feedback_value.h1.run --config configs/h1_workbench.yaml

For every query:
  * branched arm: run step 1 once per step-1 seed, snapshot s1, then run every candidate from a
    copy of s1 for R seeds. All candidates therefore share the same first step.
  * native arm: run every candidate from scratch for a few seeds (secondary comparison).

Everything is appended to two JSONL files (step-1 records, episode records) as it finishes, so
the run can be stopped and restarted: finished episodes are skipped, and a saved step 1 is
rebuilt from its record instead of being run again.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from feedback_value import records
from feedback_value.runtime.agent import new_state, rebuild_state, run_step1
from feedback_value.runtime.continuations import Params, run_episode
from feedback_value.runtime.envs import musique, workbench
from feedback_value.runtime.envs.base import Benchmark, Query
from feedback_value.runtime.faults import pick_fault_queries
from feedback_value.runtime.llm import LLM, OpenAICompatLLM

EpisodeKey = tuple[str, str, str, int, int | None]  # (query_id, arm, candidate, seed, step1_seed)


# ------------------------------------------------------------------ setting up


def select_queries(queries: list[Query], cfg: dict) -> list[Query]:
    """The queries to run: a frozen id list if given, otherwise a seeded shuffle cut to `limit`."""
    if cfg.get("query_ids_file"):
        wanted = json.loads(Path(cfg["query_ids_file"]).read_text())
        by_id = {q.id: q for q in queries}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise ValueError(
                f"{len(missing)} ids in {cfg['query_ids_file']} are not in the data, e.g. {missing[:3]}"
            )
        chosen = [by_id[i] for i in wanted]
    else:
        chosen = list(queries)
        random.Random(cfg.get("query_seed", 0)).shuffle(chosen)
    return chosen[: cfg["limit"]] if cfg.get("limit") else chosen


def pin_index_hash(cache_path: Path, index_hash: str) -> None:
    """Record the MuSiQue index hash next to the retrieval cache; refuse a cache built from another index."""
    hash_file = cache_path.with_suffix(".index_hash")
    if hash_file.exists() and hash_file.read_text().strip() != index_hash:
        raise ValueError(f"{cache_path} was built with a different index than the data now loaded")
    hash_file.parent.mkdir(parents=True, exist_ok=True)
    hash_file.write_text(index_hash + "\n")


def build_benchmark(cfg: dict) -> Benchmark:
    name = cfg["benchmark"]
    if name == "workbench":
        bench = workbench.load(cfg["data_path"])
        return dataclasses.replace(bench, queries=select_queries(bench.queries, cfg))
    if name == "musique":
        queries, pools = musique.load_pools(cfg["data_path"])
        cache_path = Path(cfg["output"]["retrieval_cache"])
        index_hash = musique.index_hash(pools)  # over ALL pools, not just the chosen queries
        pin_index_hash(cache_path, index_hash)
        print(f"MuSiQue index hash (for the pre-registration): {index_hash}")
        return musique.load(select_queries(queries, cfg), pools, cache_path)
    raise ValueError(f"unknown benchmark {name!r}")


def build_llm(model_cfg: dict) -> OpenAICompatLLM:
    return OpenAICompatLLM(
        model_cfg["name"],
        base_url=model_cfg.get("base_url"),
        temperature=model_cfg.get("temperature", 0.7),
        top_p=model_cfg.get("top_p", 1.0),
        top_k=model_cfg.get("top_k"),
        presence_penalty=model_cfg.get("presence_penalty", 0.0),
        max_tokens=model_cfg.get("max_tokens", 2048),
        thinking=model_cfg.get("thinking", False),
        logprobs=model_cfg.get("logprobs", 0),
        concurrency=model_cfg.get("concurrency", 16),
    )


# ------------------------------------------------------------------ the run


@dataclass
class Run:
    """Everything one run needs, gathered once."""

    cfg: dict
    benchmark: Benchmark
    llm: LLM
    params: Params
    done: set[EpisodeKey]
    saved_step1: dict[tuple[str, int], records.Step1Record]
    fault_ids: set[str]

    @property
    def step1_path(self) -> str:
        return self.cfg["output"]["step1"]

    @property
    def episodes_path(self) -> str:
        return self.cfg["output"]["episodes"]

    @property
    def transcripts_path(self) -> str | None:
        """Optional: every agent's chat, for debugging (smoke and pilot; large for a full run)."""
        return self.cfg["output"].get("transcripts")


def episode_key(e: records.EpisodeRecord) -> EpisodeKey:
    return (e.query_id, e.arm, e.candidate, e.seed, e.step1_seed)


def make_run(cfg: dict, benchmark: Benchmark, llm: LLM) -> Run:
    params = Params(
        **cfg.get("candidate_params", {}),
        max_turns=cfg.get("max_turns", 12),
        max_tool_chars=cfg.get("max_tool_chars", 2000),
    )
    fault_cfg = cfg.get("fault_injection") or {}
    fault_ids = pick_fault_queries(
        [q.id for q in benchmark.queries], fault_cfg.get("n_queries", 0), fault_cfg.get("fraction", 0.5)
    )
    return Run(
        cfg,
        benchmark,
        llm,
        params,
        done={episode_key(e) for e in records.read_episodes(cfg["output"]["episodes"])},
        saved_step1={(r.query_id, r.step1_seed): r for r in records.read_step1(cfg["output"]["step1"])},
        fault_ids=fault_ids,
    )


def log_failure(what: str, error: Exception) -> None:
    """A failed piece of work is not recorded, so the next run (resume) tries it again."""
    print(f"FAILED {what}: {type(error).__name__}: {error}", file=sys.stderr)


async def run_branch_group(run: Run, query: Query, step1_seed: int) -> None:
    """One step 1, then every missing (candidate, seed) branched from a copy of it."""
    todo = [
        (c, seed)
        for c in run.cfg["candidates"]
        for seed in range(run.cfg["seeds"])
        if (query.id, "branch", c, seed, step1_seed) not in run.done
    ]
    if not todo:
        return
    max_chars = run.params.max_tool_chars
    try:
        saved = run.saved_step1.get((query.id, step1_seed))
        if saved is not None:  # step 1 ran in an earlier session: rebuild s1 from its record
            step1 = saved
            s1 = rebuild_state(query, run.benchmark.make_env(query), saved, max_tool_chars=max_chars)
        else:
            step1, s1 = await run_step1(
                query,
                run.benchmark.make_env(query),
                run.llm,
                step1_seed,
                benchmark=run.benchmark.name,
                max_tool_chars=max_chars,
                inject_fault=query.id in run.fault_ids,
                probe=run.cfg.get("telemetry", {}).get("probe", True),
            )
            records.append(run.step1_path, step1)
    except Exception as e:
        return log_failure(f"step 1 of {query.id} (seed {step1_seed})", e)

    async def one(candidate: str, seed: int) -> None:
        try:
            ep = await run_episode(
                candidate,
                s1,
                run.llm,
                seed,
                run.params,
                query=query,
                benchmark=run.benchmark.name,
                step1=step1,
                transcripts=run.transcripts_path,
            )
            records.append(run.episodes_path, ep)
        except Exception as e:
            log_failure(f"{query.id} branch {candidate} seed {seed}", e)

    await asyncio.gather(*(one(c, seed) for c, seed in todo))


async def run_native_group(run: Run, query: Query) -> None:
    """Every missing (candidate, seed) from scratch, each on its own fresh environment."""
    todo = [
        (c, seed)
        for c in run.cfg["candidates"]
        for seed in range(run.cfg["native_seeds"])
        if (query.id, "native", c, seed, None) not in run.done
    ]

    async def one(candidate: str, seed: int) -> None:
        try:
            start = new_state(query, run.benchmark.make_env(query))
            ep = await run_episode(
                candidate,
                start,
                run.llm,
                seed,
                run.params,
                query=query,
                benchmark=run.benchmark.name,
                step1=None,
                transcripts=run.transcripts_path,
            )
            records.append(run.episodes_path, ep)
        except Exception as e:
            log_failure(f"{query.id} native {candidate} seed {seed}", e)

    await asyncio.gather(*(one(c, seed) for c, seed in todo))


async def run_h1(cfg: dict, benchmark: Benchmark, llm: LLM) -> None:
    run = make_run(cfg, benchmark, llm)
    jobs = []
    for query in benchmark.queries:
        if "branch" in cfg["arms"]:
            jobs += [run_branch_group(run, query, s) for s in range(cfg.get("step1_seeds", 1))]
        if "native" in cfg["arms"]:
            jobs.append(run_native_group(run, query))

    # Each group fans out into up to R*K episodes, so keep only a few groups open at once:
    # an open group holds its snapshot (for WorkBench, a copy of the databases) in memory.
    concurrency = cfg["model"].get("concurrency", 16)
    open_groups = asyncio.Semaphore(max(1, concurrency // max(1, len(cfg["candidates"]))))

    async def limited(job):
        async with open_groups:
            await job

    await asyncio.gather(*(limited(j) for j in jobs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML config, e.g. configs/h1_workbench.yaml")
    cfg = yaml.safe_load(Path(parser.parse_args().config).read_text())
    benchmark = build_benchmark(cfg)
    print(f"{benchmark.name}: {len(benchmark.queries)} queries -> {cfg['output']['episodes']}")
    llm = build_llm(cfg["model"])
    asyncio.run(run_h1(cfg, benchmark, llm))
    print(
        f"{len(llm.retry_errors)} retried attempts"
        + (f", e.g. {llm.retry_errors[:2]}" if llm.retry_errors else "")
    )


if __name__ == "__main__":
    main()
