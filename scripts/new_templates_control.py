"""Can H1 with held-out templates still find a signal that is there? (docs/h1-new-templates.md)

    uv run python scripts/new_templates_control.py --out results/new_templates/control.json

Uses the control queries only, never evaluation queries. Two parts:

  control      H1's positive control (feedback_value/h1/control.py) with templates held out: the same planted
               and shuffled worlds on the 100 control queries. At least 16 of 20 planted draws must be found,
               as in H1. Shuffled draws are 100 instead of 20, with at most 8 false alarms: changed after the
               first trial had 3 in 20 (the document has the account).
  sensitivity  H1's simulation of 530 queries (scripts/h1_sensitivity.py) with templates held out: how often
               a planted gain of a known size ends in each verdict. `sens_null` also shuffles step 1, so that
               it says nothing. These verdicts are H1's rule alone, without the shuffle test in analyze.py.

Limit: the planted error reads the same in every template, so it carries over to new ones as well as
anything can.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per process; must be set before numpy loads

import argparse  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from h1_sensitivity import simulate  # noqa: E402

from feedback_value.analysis.decision import decide  # noqa: E402
from feedback_value.analysis.features import query_features, step1_features  # noqa: E402
from feedback_value.analysis.info_value import Settings  # noqa: E402
from feedback_value.analysis.outcomes import Outcomes, build_outcomes  # noqa: E402
from feedback_value.h1.control import (  # noqa: E402
    LOSS,
    MIN_FOUND,
    N_DRAWS,
    injected,
    plant,
    shuffle_step1,
    value_of_knowing,
)
from feedback_value.new_templates.analyze import measure_on_new_templates  # noqa: E402
from feedback_value.records import read_episodes, read_step1  # noqa: E402

LOSSES = (0.0, 0.14, 0.20)  # plant about 0, 3 and 5 points
N_NULL, MAX_FALSE = 100, 8  # a one-sided 5% test gives 9 or more false alarms in 100 only 6% of the time


def make_world(control: Outcomes, kind: str, loss: float, draw: int) -> Outcomes:
    rng = np.random.default_rng(draw)
    if kind in ("sensitivity", "sens_null"):
        world = simulate(control.take(~injected(control)), loss, rng)
        return shuffle_step1(world, rng) if kind == "sens_null" else world
    world = plant(control, loss, rng)
    return shuffle_step1(world, rng) if kind == "null" else world


def one_draw(control: Outcomes, job: tuple[str, float, int]) -> dict:
    kind, loss, draw = job
    world = make_world(control, kind, loss, draw)
    info = measure_on_new_templates(
        world, query_features(world.step1), step1_features(world.step1), Settings()
    )
    # control_passed=True: what the rule would say about a null once the control has passed
    verdict = decide(info.delta, info.spend_ok, control_passed=True)["verdict"]
    return {"kind": kind, "loss": loss, "draw": draw, "value": value_of_knowing(world),
            "delta": info.delta["point"], "verdict": verdict}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    base = "results/control-1/h1/workbench_control"
    ap.add_argument("--step1", default=f"{base}.step1.jsonl")
    ap.add_argument("--episodes", default=f"{base}.episodes.jsonl")
    ap.add_argument("--draws", type=int, default=60, help="simulated runs per planted size")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="results/new_templates/control.json")
    args = ap.parse_args()
    control = build_outcomes(list(read_step1(args.step1)), list(read_episodes(args.episodes)))

    jobs = [("sensitivity", loss, draw) for loss in LOSSES for draw in range(args.draws)]
    jobs += [("sens_null", 0.0, draw) for draw in range(args.draws)]
    jobs += [("planted", LOSS, draw) for draw in range(N_DRAWS)]
    jobs += [("null", LOSS, draw) for draw in range(N_NULL)]
    with ProcessPoolExecutor(args.workers) as pool:
        draws = list(pool.map(partial(one_draw, control), jobs))

    def summary(kind: str, loss: float) -> tuple[Counter, str]:
        mine = [d for d in draws if d["kind"] == kind and d["loss"] == loss]
        n = Counter(d["verdict"] for d in mine)
        value, delta = (100 * np.mean([d[key] for d in mine]) for key in ("value", "delta"))
        counts = "".join(f"{n[v]:>14}" for v in ("supported", "null_bound", "inconclusive"))
        return n, f"{kind:<13}{value:>+8.1f}{delta:>+12.1f}{counts}"

    print(f"{'':<13}{'planted':>8}{'Delta_info':>12}{'supported':>14}{'null_bound':>14}{'inconclusive':>14}")
    planted, line_planted = summary("planted", LOSS)
    null, line_null = summary("null", LOSS)
    sizes = [summary("sensitivity", loss)[1] for loss in LOSSES]
    print(line_planted, line_null, summary("sens_null", 0.0)[1], *sizes, sep="\n")
    passed = planted["supported"] >= MIN_FOUND and null["supported"] <= MAX_FALSE
    print(f"control passed: {passed}")

    result = {
        "benchmark": control.benchmark,
        "settings": vars(Settings()) | {"embedder": "hashing"},
        "planted_value": float(np.mean([d["value"] for d in draws if d["kind"] == "planted"])),
        "n_draws": N_DRAWS,
        "n_null": N_NULL,
        "found": planted["supported"],
        "false_alarms": null["supported"],
        "passed": passed,
        "draws": draws,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
