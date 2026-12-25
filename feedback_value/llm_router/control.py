"""Can the LLM router see information in step 1 when it is there? Run this before analyze.py.

    python -m feedback_value.llm_router.control \
        --step1 results/h1-musique-1/h1/musique.step1.jsonl \
        --episodes results/h1-musique-1/h1/musique.episodes.jsonl \
        --reads results/llm_router_4b/musique.jsonl \
        --control-reads results/llm_router_4b/control_musique.jsonl \
        --out results/llm_router_4b/control.json

For a random half of the queries the model was shown an error message instead of step 1's result. Outcomes are
then planted as in H1's control: after an error every candidate but the best fixed one loses a share of its
successes, otherwise the best fixed one does. In the null worlds the outcomes are the same, but what step 1
added to the scores comes from a random other query.

It uses evaluation records, because no others have all eight candidates on MuSiQue. So it reports only the
planted and null worlds, never the result on the real outcomes. About 15 to 40 minutes on 10 cores.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per process; must be set before numpy loads

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from feedback_value.analysis.decision import decide  # noqa: E402
from feedback_value.analysis.info_value import Settings  # noqa: E402
from feedback_value.analysis.outcomes import Outcomes  # noqa: E402
from feedback_value.h1.control import plant, value_of_knowing  # noqa: E402
from feedback_value.llm_router.records import read, select  # noqa: E402
from feedback_value.llm_router.routers import (  # noqa: E402
    Allowance,
    Reads,
    compare,
    h1_allowance,
    load_outcomes,
    null_scores,
    route_reads,
    to_reads,
)

MAIN_LOSS = 0.35  # knowing the error is then worth about 7 points on MuSiQue, as in H1's control
POWER_LOSSES = (0.25, 0.18)  # about 4.6 and 3.0 points
N_PLANTED, MIN_FOUND = 20, 16
# H1's interval is a little too narrow, so a useless step 1 is "supported" in about 7% of the null worlds, not
# 5%. A sound control then has 13 or more in 100 only 2% of the time (docs/llm-router.md, "Control").
N_NULL, MAX_FALSE = 100, 12
N_POWER = 100


@dataclass
class ControlData:
    outcomes: Outcomes  # its step-1 records are marked where the model was shown the error
    without: Reads
    with_step1: Reads
    allowance: Allowance  # H1's own, from the real outcomes
    s: Settings


def show_errors(
    outcomes: Outcomes, real: Reads, edited: Reads, edited_ids: list[str]
) -> tuple[Outcomes, Reads]:
    """Mark the queries whose step 1 was edited, and use what the model said about the edited one."""
    error = np.isin(outcomes.query_ids, edited_ids)
    if error.sum() != len(outcomes) // 2 or len(edited_ids) != error.sum():
        raise ValueError(f"the error should be in half of {len(outcomes)} queries, not {len(edited_ids)}")
    step1 = [replace(r, fault_injected=bool(e)) for r, e in zip(outcomes.step1, error, strict=True)]
    logprobs, tokens = real.logprobs.copy(), real.tokens.copy()
    logprobs[error], tokens[error] = edited.logprobs, edited.tokens
    return replace(outcomes, step1=step1), Reads(logprobs, tokens)


def one_world(data: ControlData, job: tuple[str, float, int]) -> dict:
    """Plant the outcomes, train both routers, and apply H1's rule (without the shuffle test)."""
    kind, loss, draw = job
    rng = np.random.default_rng(draw)
    world = plant(data.outcomes, loss, rng)
    without, scores = data.without.scores, data.with_step1.scores
    if kind == "null":
        scores = null_scores(without, scores, rng)
    ol = route_reads(world, without, data.without.tokens, data.allowance, data.s)
    cl = route_reads(world, scores, data.with_step1.tokens, data.allowance, data.s)
    delta = compare(world, cl.acc, ol.acc, data.s)
    spend_ok = bool(cl.cost.mean() <= data.allowance.mean)
    return {
        "kind": kind,
        "loss": loss,
        "draw": draw,
        "value": value_of_knowing(world),
        "delta": delta["point"],
        "lower95_one_sided": delta["lower95_one_sided"],
        "spend_ok": spend_ok,
        "supported": decide(delta, spend_ok, control_passed=None)["supported"],
    }


_data: ControlData | None = None  # one copy per worker process, instead of one per job


def _set_data(data: ControlData) -> None:
    global _data
    _data = data


def _work(job: tuple[str, float, int]) -> dict:
    return one_world(_data, job)


def run_worlds(data: ControlData, jobs: list[tuple[str, float, int]], workers: int) -> list[dict]:
    if workers <= 1:
        return [one_world(data, job) for job in jobs]
    with ProcessPoolExecutor(workers, initializer=_set_data, initargs=(data,)) as pool:
        return list(pool.map(_work, jobs))


def judge(draws: list[dict]) -> dict:
    """Counts per row of the document's table, and whether the control passed."""

    def row(kind: str, loss: float) -> dict:
        rows = [d for d in draws if d["kind"] == kind and d["loss"] == loss]
        return {
            "loss": loss,
            "n": len(rows),
            "supported": sum(d["supported"] for d in rows),
            "over_budget": sum(not d["spend_ok"] for d in rows),
            "mean_delta": float(np.mean([d["delta"] for d in rows])),
            "value": float(np.mean([d["value"] for d in rows])),
        }

    planted, null = row("planted", MAIN_LOSS), row("null", MAIN_LOSS)
    return {
        "planted": planted,
        "null": null,
        "power": [row("power", loss) for loss in POWER_LOSSES],
        "passed": bool(planted["supported"] >= MIN_FOUND and null["supported"] <= MAX_FALSE),
    }


def all_jobs() -> list[tuple[str, float, int]]:
    return (
        [("planted", MAIN_LOSS, d) for d in range(N_PLANTED)]
        + [("null", MAIN_LOSS, d) for d in range(N_NULL)]
        + [("power", loss, d) for loss in POWER_LOSSES for d in range(N_POWER)]
    )


def format_control(r: dict) -> str:
    def line(name: str, row: dict, rule: str) -> str:
        return (
            f"  {name:<8} loses {row['loss']:.0%}: supported in {row['supported']:>3} of {row['n']}{rule}; "
            f"Delta_info {100 * row['mean_delta']:+.1f} on average, {row['over_budget']} over budget"
        )

    worth = 100 * r["planted"]["value"]
    return "\n".join(
        [
            f"control of the LLM router on {r['benchmark']} ({r['model']}): {r['n_queries']} queries",
            line("planted", r["planted"], f" (needs {MIN_FOUND})") + f"; the error is worth {worth:+.1f}",
            line("null", r["null"], f" (at most {MAX_FALSE})"),
            *(line("power", p, f"; the error is worth {100 * p['value']:+.1f}") for p in r["power"]),
            f"control passed: {r['passed']}",
        ]
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--reads", required=True, help="the model's answers on the real first steps")
    ap.add_argument("--control-reads", required=True, help="its answers where step 1 ended in the error")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    s = Settings()
    outcomes = load_outcomes(args.step1, args.episodes)
    ids = list(outcomes.query_ids)
    saved, edited = list(read(args.reads)), list(read(args.control_reads))
    without = select(saved, ids, ask="score", sees_step1=False, fault_injected=False)
    real = select(saved, ids, ask="score", sees_step1=True, fault_injected=False)
    edited_ids = [q for q in ids if q in {r.query_id for r in edited}]
    with_error = select(edited, edited_ids, ask="score", sees_step1=True, fault_injected=True)
    sources = {(r.model, r.prompt_hash) for r in without + real + with_error}
    if len(sources) != 1:
        raise SystemExit("the answers come from several models or prompts")
    ((model, prompt),) = sources

    marked, with_step1 = show_errors(outcomes, to_reads(real), to_reads(with_error), edited_ids)
    data = ControlData(marked, to_reads(without), with_step1, h1_allowance(outcomes, s), s)
    draws = run_worlds(data, all_jobs(), args.workers)
    result = {
        "benchmark": outcomes.step1[0].benchmark,
        "model": model,
        "prompt_hash": prompt,
        "n_queries": len(ids),
        "settings": vars(s),
        **judge(draws),
        "draws": draws,
    }
    print(format_control(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
