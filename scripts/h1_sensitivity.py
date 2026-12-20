"""How large a gain can the H1 rule detect with 530 queries, and what does its "null" really rule out?

    uv run python scripts/h1_sensitivity.py \
        --step1 results/control-1/h1/workbench_control.step1.jsonl \
        --episodes results/control-1/h1/workbench_control.episodes.jsonl --out results/h1/sensitivity.json

Uses control queries only, never evaluation queries. Each simulated world:
  1. draws 530 queries with replacement from the 50 control queries that had no injected error;
  2. draws new outcomes (4 seeds) around each query's observed success rates, pulled 20% towards the
     candidate's mean, because four seeds make the observed rates look more extreme than they are;
  3. gives a random half of them the injected error as their step 1, which the query does not reveal;
  4. plants a crossover on that error, as the positive control does (feedback_value/h1/control.py).
Then it applies the full H1 rule and counts the verdicts. About 10 minutes on 12 cores.

Limits: copies of one query can land in different folds, so the query-only router looks a little better than
it would on 530 different queries. The bootstrap resamples only the 39 templates those 50 queries have.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from feedback_value.analysis.decision import decide
from feedback_value.analysis.features import query_features, step1_features
from feedback_value.analysis.info_value import Settings, measure_info_value
from feedback_value.analysis.outcomes import Outcomes, build_outcomes
from feedback_value.h1.control import injected, plant, value_of_knowing
from feedback_value.records import read_episodes, read_step1

LOSSES = (0.0, 0.10, 0.14, 0.20)  # plant about 0, 2, 3 and 5 points
N_QUERIES, N_SEEDS, SHRINK = 530, 4, 0.2
ERROR = {
    "observation": "Error: the service timed out. Please retry the same call.",
    "flags": {"tool_error": True, "state_changed": False, "empty_result": False},
    "fault_injected": True,
}


def simulate(clean: Outcomes, loss: float, rng: np.random.Generator) -> Outcomes:
    world = clean.take(rng.integers(0, len(clean), N_QUERIES))
    rates = (1 - SHRINK) * world.acc + SHRINK * clean.acc.mean(axis=0)
    has_error = rng.permutation(N_QUERIES) < N_QUERIES // 2
    step1 = [
        replace(r, query_id=f"{r.query_id}#{i}", **(ERROR if error else {}))
        for i, (r, error) in enumerate(zip(world.step1, has_error, strict=True))
    ]
    world = replace(
        world,
        query_ids=np.array([r.query_id for r in step1]),
        step1=step1,
        acc=rng.binomial(N_SEEDS, rates) / N_SEEDS,
    )
    return plant(world, loss, rng)


def one_draw(clean: Outcomes, job: tuple[float, int]) -> dict:
    loss, draw = job
    world = simulate(clean, loss, np.random.default_rng(draw))
    info = measure_info_value(world, query_features, step1_features, Settings())
    # control_passed=True: what the rule would say about a null once the positive control has passed
    verdict = decide(info.delta, info.spend_ok, control_passed=True)["verdict"]
    return {"loss": loss, "value": value_of_knowing(world), "delta": info.delta["point"], "verdict": verdict}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--out", default="results/h1/sensitivity.json")
    args = ap.parse_args()
    control = build_outcomes(list(read_step1(args.step1)), list(read_episodes(args.episodes)))
    clean = control.take(~injected(control))

    jobs = [(loss, draw) for loss in LOSSES for draw in range(args.draws)]
    with ProcessPoolExecutor() as pool:
        draws = list(pool.map(partial(one_draw, clean), jobs))

    print(f"{'planted':>8}{'Delta_info':>12}{'supported':>11}{'null_bound':>12}{'inconclusive':>14}")
    for loss in LOSSES:
        mine = [d for d in draws if d["loss"] == loss]
        n = Counter(d["verdict"] for d in mine)
        planted, found = (100 * np.mean([d[k] for d in mine]) for k in ("value", "delta"))
        print(
            f"{planted:>+8.1f}{found:>+12.1f}{n['supported']:>11}{n['null_bound']:>12}{n['inconclusive']:>14}"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(draws, indent=1))


if __name__ == "__main__":
    main()
