"""H1 positive control: can the pipeline see information in step 1 when we know that it is there?

    python -m feedback_value.h1.control \
        --step1 results/control-1/h1/workbench_control.step1.jsonl \
        --episodes results/control-1/h1/workbench_control.episodes.jsonl --out results/h1/control.json

The first control injected a timeout into step 1 for half of the 100 control queries and hoped that the best
candidate would change. It did not: agents repeat the call and carry on, so there was nothing to find
(docs/control.md). This control keeps those real records and plants the change in the outcomes instead:

  planted   after an injected error, every candidate except the best fixed one loses a share LOSS of its
            successes; without an error, the best fixed one loses them. Only step 1 tells which case it is.
  null      the same planted outcomes, but the step-1 records are shuffled between the queries. Step 1 looks
            as before and says nothing about its own query.

Each world is drawn N_DRAWS times (which successes are lost, and the shuffle). The control passes if the full
H1 rule says "supported" in at least MIN_FOUND planted draws and in at most MAX_FALSE null draws.

What this shows is that the analysis works on data like ours. It does not show that a real runtime event can
change the best candidate; that is H1's own question.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from feedback_value.analysis.decision import decide
from feedback_value.analysis.features import get_embedder, query_features, step1_features
from feedback_value.analysis.info_value import Settings, measure_info_value
from feedback_value.analysis.outcomes import (
    Outcomes,
    best_fixed_arm,
    build_outcomes,
    fixed_arm_table,
    single_benchmark,
)
from feedback_value.records import read_episodes, read_step1

LOSS = 0.25  # plants a value of about 7 points; set from that size alone, before any pass rate was computed
N_DRAWS = 20
MIN_FOUND = 16  # of 20 planted draws: 80% power
MAX_FALSE = 2  # of 20 null draws: the rule is a one-sided 5% test, which gives 3 or more only 8% of the time


def injected(outcomes: Outcomes) -> np.ndarray:
    """(n,) True where step 1 ended in the injected error."""
    return np.array([r.fault_injected for r in outcomes.step1])


def plant(outcomes: Outcomes, loss: float, rng: np.random.Generator) -> Outcomes:
    """Make the best candidate depend on the injected error, by turning some real successes into failures."""
    favourite = outcomes.candidates.index(best_fixed_arm(fixed_arm_table(outcomes)))
    is_favourite = np.arange(len(outcomes.candidates)) == favourite
    loses = is_favourite[None, :] != injected(outcomes)[:, None]
    successes = np.rint(outcomes.acc * outcomes.n_seeds).astype(int)
    kept = rng.binomial(successes, 1 - loss)
    acc = np.where(loses, kept / outcomes.n_seeds, outcomes.acc)
    # The half-seed means no longer match; nan makes the split-seed oracle refuse rather than mislead.
    return replace(outcomes, acc=acc, acc_halves=np.full_like(outcomes.acc_halves, np.nan))


def shuffle_step1(outcomes: Outcomes, rng: np.random.Generator) -> Outcomes:
    """Give every query the step 1 of a random query. The query's own text, id and group stay."""
    step1 = [
        replace(outcomes.step1[j], query_id=own.query_id, query=own.query, group=own.group)
        for own, j in zip(outcomes.step1, rng.permutation(len(outcomes)), strict=True)
    ]
    return replace(outcomes, step1=step1)


def value_of_knowing(outcomes: Outcomes) -> float:
    """What knowing about the error, and nothing else, gains over the best fixed candidate.

    The size of the planted signal. Picked and scored on the same queries, so a little too high.
    """
    error = injected(outcomes)
    informed = sum(outcomes.acc[rows].mean(axis=0).max() * rows.mean() for rows in (error, ~error))
    return float(informed - outcomes.acc.mean(axis=0).max())


def run_control(outcomes: Outcomes, s: Settings, embedder: str, n_draws: int = N_DRAWS) -> dict:
    """The whole control: the records as they ran, then the planted and the null worlds."""
    embed = get_embedder(embedder)
    ol_features, cl_features = partial(query_features, embed=embed), partial(step1_features, embed=embed)

    def verdict(world: Outcomes) -> dict:
        info = measure_info_value(world, ol_features, cl_features, s)
        supported = decide(info.delta, info.spend_ok, control_passed=None)["supported"]
        return {"delta_info": info.delta, "spend_ok": info.spend_ok, "supported": supported}

    planted, null, planted_value = [], [], []
    for draw in range(n_draws):
        rng = np.random.default_rng(draw)
        world = plant(outcomes, LOSS, rng)
        planted_value.append(value_of_knowing(world))
        planted.append(verdict(world))
        null.append(verdict(shuffle_step1(world, rng)))

    found, false_alarms = sum(d["supported"] for d in planted), sum(d["supported"] for d in null)
    min_found, max_false = MIN_FOUND / N_DRAWS * n_draws, MAX_FALSE / N_DRAWS * n_draws
    return {
        "benchmark": outcomes.benchmark,
        "n_queries": len(set(outcomes.query_ids)),
        "settings": vars(s) | {"embedder": embedder},
        "loss": LOSS,
        "n_draws": n_draws,
        "as_run": verdict(outcomes) | {"value_of_knowing": value_of_knowing(outcomes)},
        "planted_value": float(np.mean(planted_value)),
        "found": found,
        "false_alarms": false_alarms,
        "passed": bool(found >= min_found and false_alarms <= max_false),
        "planted": planted,
        "null": null,
    }


def format_control(r: dict) -> str:
    def pts(x: float) -> str:
        return f"{100 * x:+.1f}"

    def line(name: str, draws: list[dict], n_supported: int) -> str:
        points = [d["delta_info"]["point"] for d in draws]
        return (
            f"  {name:<9}Delta_info {pts(np.mean(points))} on average (from {pts(min(points))} to "
            f"{pts(max(points))}), supported in {n_supported} of {len(draws)} draws"
        )

    as_run = r["as_run"]
    return "\n".join(
        [
            f"positive control on {r['benchmark']}: {r['n_queries']} queries, "
            f"{r['settings']['n_splits']} splits per estimate",
            f"  as run   Delta_info {pts(as_run['delta_info']['point'])}, lower bound "
            f"{pts(as_run['delta_info']['lower95_one_sided'])}; knowing the error is worth at most "
            f"{pts(as_run['value_of_knowing'])} (picked and scored on the same queries)",
            f"planted: knowing the error is worth {pts(r['planted_value'])} points",
            line("planted", r["planted"], r["found"]),
            line("null", r["null"], r["false_alarms"]),
            f"control passed: {r['passed']}",
        ]
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", required=True, help="Step1Record JSONL of the injected-error run")
    ap.add_argument("--episodes", required=True, help="EpisodeRecord JSONL of the same run")
    ap.add_argument("--learner", choices=["logistic", "gbdt"], default="logistic")
    ap.add_argument("--embedder", choices=["hashing", "sentence"], default="hashing")
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--splits", type=int, default=Settings.n_splits)
    ap.add_argument("--boot", type=int, default=Settings.n_boot)
    ap.add_argument("--out", default="results/h1/control.json")
    args = ap.parse_args(argv)

    _, step1, episodes = single_benchmark(list(read_step1(args.step1)), list(read_episodes(args.episodes)))
    s = Settings(learner=args.learner, n_boot=args.boot, n_splits=args.splits)
    result = run_control(build_outcomes(step1, episodes), s, args.embedder, args.draws)
    print(format_control(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
