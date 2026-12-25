"""Does step 1 help on a NEW kind of task? H1 with whole task templates held out (docs/h1-new-templates.md).

    python -m feedback_value.new_templates.analyze \
        --step1 results/h1-workbench-1/h1/workbench.step1.jsonl \
        --episodes results/h1-workbench-1/h1/workbench.episodes.jsonl \
        --control results/new_templates/control.json --out results/new_templates/workbench.json

H1's folds keep a query together, but its template is usually in the training part too. The query-only router
can then recognise the task and may already know which candidate suits it, which leaves step 1 little to add.
Here no template is ever in both parts: not in the outer folds, not where the routers are tuned, and not where
the allowance B* is set. Everything else is H1's own code: features, learner, fallback, spend rule, bootstrap.

The mean is still over queries, so the numbers can be compared with H1's.

One condition is added to H1's rule. On new templates the query-only router can do harm, because it learned
quirks of the old ones, and then even a meaningless step 1 can look like a gain by diluting them. So a gain
counts only if it also beats the gains on copies of the data with step 1 shuffled between the queries.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.analysis.cv import group_per_query, per_query_mean
from feedback_value.analysis.decision import decide
from feedback_value.analysis.features import get_embedder, query_features, step1_features
from feedback_value.analysis.info_value import (
    InfoValue,
    Settings,
    measure_info_value,
    realized_per_query,
    run_split,
    split_settings,
)
from feedback_value.analysis.outcomes import Outcomes, best_fixed_arm, build_outcomes, fixed_arm_table
from feedback_value.h1.analyze import load, load_control, pts, summarize_policy

N_SHUFFLES = 199  # the real gain must be among the 10 largest of 200: a one-sided 5% test
MOSTLY_FALLBACK = 0.5  # above this share of folds, a null is about the fallback, not about step 1


def measure_on_new_templates(
    outcomes: Outcomes, x_ol: np.ndarray, x_cl: np.ndarray, s: Settings
) -> InfoValue:
    """`measure_info_value`, with folds that keep templates together."""
    # H1's code never splits rows with the same query id, in any fold. Give it the template as the id.
    by_template = replace(outcomes, query_ids=outcomes.groups)
    splits = [run_split(by_template, x_ol, x_cl, split_s) for split_s in split_settings(s)]

    per_split = []  # from here on by real query again, as in H1
    for split in splits:
        ids, acc_ol, cost_ol = realized_per_query(outcomes, split.open_loop.choice)
        _, acc_cl, cost_cl = realized_per_query(outcomes, split.closed_loop.choice)
        fold_budget = np.array([split.budgets[int(f)] for f in split.folds])
        _, allowance = per_query_mean(fold_budget, outcomes.query_ids)
        per_split.append((acc_ol, cost_ol, acc_cl, cost_cl, allowance))
    acc_ol, cost_ol, acc_cl, cost_cl, allowance = np.mean(per_split, axis=0)

    groups = group_per_query(outcomes.query_ids, outcomes.groups)
    delta = bootstrap_mean(acc_cl - acc_ol, s.n_boot, s.seed, groups)
    delta_per_split = [float((row[2] - row[0]).mean()) for row in per_split]
    return InfoValue(splits, ids, acc_ol, acc_cl, cost_ol, cost_cl, allowance, delta, delta_per_split)


def shuffled_gain(outcomes: Outcomes, x_ol: np.ndarray, x_cl: np.ndarray, s: Settings, draw: int) -> float:
    """Delta_info when every query gets the step 1 of a random query, as in H1's `shuffle_step1`."""
    order = np.random.default_rng(draw).permutation(len(outcomes))
    x_step1 = x_cl[:, x_ol.shape[1] :]  # pi_CL's features are the query's own, then those of step 1
    return measure_on_new_templates(outcomes, x_ol, np.hstack([x_ol, x_step1[order]]), s).delta["point"]


def shuffle_test(
    gain: float, outcomes: Outcomes, x_ol: np.ndarray, x_cl: np.ndarray, s: Settings, n: int, workers: int
) -> dict:
    """Is the gain larger than step 1 gives when it says nothing about its own query?"""
    one = partial(shuffled_gain, outcomes, x_ol, x_cl, s)
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=threadpool_limits, initargs=(1,)) as pool:
            gains = list(pool.map(one, range(n)))
    else:
        gains = [one(draw) for draw in range(n)]
    p = (1 + sum(g >= gain for g in gains)) / (n + 1)
    return {"p": p, "passed": bool(p <= 0.05), "mean": float(np.mean(gains)), "gains": gains}


def judge(delta: dict, spend_ok: bool, control: dict | None, shuffled: dict) -> dict:
    """H1's rule, and a gain must also pass the shuffle test."""
    decision = decide(delta, spend_ok, None if control is None else control["passed"])
    if decision["supported"] and not shuffled["passed"]:
        decision |= {"verdict": "inconclusive", "supported": False}
    return decision


def reading(decision: dict, fallback_share_cl: float, benchmark: str) -> str:
    """What the verdict lets us say, fixed in docs/h1-new-templates.md before the run."""
    new = "groups of linked questions" if benchmark == "musique" else "kinds of task"
    mostly_fallback = fallback_share_cl > MOSTLY_FALLBACK
    if decision["verdict"] == "supported":
        flag = " (but the router with step 1 fell back in most folds)" if mostly_fallback else ""
        return f"step 1 helps on new {new}; H1's result is limited to familiar ones{flag}"
    if decision["verdict"] == "inconclusive":
        return f"not settled: H1 is shown for familiar {new} only"
    if mostly_fallback:
        return "null, but mostly because the router with step 1 fell back to a fixed candidate"
    return f"no gain found on new {new} either"


def analyze(
    outcomes: Outcomes,
    s: Settings,
    embedder: str = "hashing",
    control: dict | None = None,
    n_shuffles: int = N_SHUFFLES,
    workers: int = 1,
) -> dict:
    embed = get_embedder(embedder)
    ol_features, cl_features = partial(query_features, embed=embed), partial(step1_features, embed=embed)
    x_ol, x_cl = ol_features(outcomes.step1), cl_features(outcomes.step1)
    new = measure_on_new_templates(outcomes, x_ol, x_cl, s)
    familiar = measure_info_value(outcomes, ol_features, cl_features, s)  # H1 itself

    table = fixed_arm_table(outcomes)
    best = best_fixed_arm(table)
    _, acc_best = per_query_mean(outcomes.acc[:, outcomes.candidates.index(best)], outcomes.query_ids)
    groups = group_per_query(outcomes.query_ids, outcomes.groups)

    def interval(values: np.ndarray) -> dict:
        return bootstrap_mean(values, s.n_boot, s.seed, groups)

    shuffled = shuffle_test(new.delta["point"], outcomes, x_ol, x_cl, s, n_shuffles, workers)
    decision = judge(new.delta, new.spend_ok, control, shuffled)
    pi_cl = summarize_policy(new, "cl")
    same = [np.mean(split.open_loop.choice == split.closed_loop.choice) for split in new.splits]
    return {
        "benchmark": outcomes.benchmark,
        "n_queries": int(len(new.query_ids)),
        "n_templates": int(len(np.unique(groups))),
        "settings": vars(s) | {"embedder": embedder},
        "pi_ol": summarize_policy(new, "ol"),
        "pi_cl": pi_cl,
        "same_choice_share": float(np.mean(same)),
        "delta_info": new.delta,
        "shuffled_step1": shuffled,
        "delta_info_per_split": new.delta_per_split,
        "allowance": float(new.allowance.mean()),
        "spend_ok": new.spend_ok,
        "extra_spend_vs_ol": new.extra_spend,
        "best_fixed_arm": {"name": best, **table[best]},
        "pi_ol_minus_best_fixed": interval(new.acc_ol - acc_best),
        "pi_cl_minus_best_fixed": interval(new.acc_cl - acc_best),
        "h1_delta_info": familiar.delta,
        "new_minus_familiar": interval((new.acc_cl - new.acc_ol) - (familiar.acc_cl - familiar.acc_ol)),
        "positive_control": control,
        "decision": decision,
        "reading": reading(decision, pi_cl["fallback_share"], outcomes.benchmark),
    }


def format_report(r: dict) -> str:
    def show(d: dict) -> str:
        return f"{pts(d['point'])} points   90% CI [{pts(d['ci90'][0])}, {pts(d['ci90'][1])}]"

    best = r["best_fixed_arm"]
    lines = [
        f"H1 on new templates, {r['benchmark']}: {r['n_queries']} queries in {r['n_templates']} templates "
        f"(learner={r['settings']['learner']}, embedder={r['settings']['embedder']})",
        "",
        f"{'policy':<24}{'acc':>8}{'tokens':>10}{'fallback':>10}",
        f"  {'best fixed: ' + best['name']:<22}{best['acc']:>8.3f}{best['cost']:>10.0f}",
    ]
    for name in ("pi_ol", "pi_cl"):
        p = r[name]
        lines.append(f"  {name:<22}{p['acc']:>8.3f}{p['spend']:>10.0f}{p['fallback_share']:>10.0%}")
    lines += [
        "",
        f"Delta_info on new templates:       {show(r['delta_info'])}",
        f"  with step 1 shuffled:            {pts(r['shuffled_step1']['mean'])} points on average; "
        f"the real one beats it: {r['shuffled_step1']['passed']} (p = {r['shuffled_step1']['p']:.3f})",
        f"Delta_info in H1 (familiar):       {show(r['h1_delta_info'])}",
        f"new minus familiar:                {show(r['new_minus_familiar'])}",
        f"pi_OL minus the best fixed arm:    {show(r['pi_ol_minus_best_fixed'])}",
        f"pi_CL minus the best fixed arm:    {show(r['pi_cl_minus_best_fixed'])}",
        f"both policies pick the same candidate for {r['same_choice_share']:.0%} of the queries",
        f"spend rule (pi_CL within B* = {r['allowance']:.0f}): {r['spend_ok']}"
        f"   pi_CL spent {100 * r['extra_spend_vs_ol']:+.0f}% vs pi_OL",
        "",
        f"verdict: {r['decision']['verdict']}",
        f"reading: {r['reading']}",
    ]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", nargs="+", required=True, help="Step1Record JSONL file(s)")
    ap.add_argument("--episodes", nargs="+", required=True, help="EpisodeRecord JSONL file(s)")
    ap.add_argument(
        "--control", help="result of scripts/new_templates_control.py; without it no null is a bound"
    )
    ap.add_argument("--benchmark", help="needed only if the files hold several benchmarks")
    ap.add_argument("--learner", choices=["logistic", "gbdt"], default="logistic")
    ap.add_argument("--embedder", choices=["hashing", "sentence"], default="hashing")
    ap.add_argument("--splits", type=int, default=Settings.n_splits)
    ap.add_argument("--boot", type=int, default=Settings.n_boot)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    s = Settings(learner=args.learner, n_boot=args.boot, n_splits=args.splits)
    control = load_control(args.control, s, args.embedder)
    if control is not None:
        control.pop("draws", None)  # they stay in the control's own file
    name, step1, episodes, _ = load(args.step1, args.episodes, args.benchmark)
    if control is not None and control["benchmark"] != name:
        raise SystemExit(f"{args.control} is a control for {control['benchmark']}, not for {name}")
    result = analyze(
        build_outcomes(step1, episodes, arm="branch"), s, args.embedder, control, workers=args.workers
    )
    print(format_report(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
