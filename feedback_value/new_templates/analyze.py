"""H1 with whole templates held out: does step 1 help to route a NEW kind of task? (docs/h1-new-templates.md)

    python -m feedback_value.new_templates.analyze \
        --step1 results/h1-workbench-1/h1/workbench.step1.jsonl \
        --episodes results/h1-workbench-1/h1/workbench.episodes.jsonl \
        --out results/new_templates_workbench.json

H1's folds keep a query together but not its template, so the query-only router has usually been trained on
other queries of the same template. That may make the query look better, and step 1 less useful, than they
would be on a new kind of task. Here a template is never in both the training and the test part.

Everything else is H1's own frozen code: policies, budget B*, 97% headroom, 10 splits, bootstrap by template.
That code draws its folds, outer and inner, from `query_ids`. So we hand it a table whose `query_ids` are the
templates, take its choices, and score them per query on the real table.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.analysis.cv import group_per_query, per_query_mean
from feedback_value.analysis.decision import MARGIN
from feedback_value.analysis.features import get_embedder, query_features, step1_features
from feedback_value.analysis.info_value import Settings, realized_per_query, run_split, split_settings
from feedback_value.analysis.outcomes import Outcomes, best_fixed_arm, build_outcomes, fixed_arm_table
from feedback_value.h1.analyze import load, pts

FOLDS = ("shared", "new")  # shared: H1's own folds, as a check that we reproduce it; new: templates held out


def run(outcomes: Outcomes, x_ol: np.ndarray, x_cl: np.ndarray, s: Settings, folds: str) -> dict:
    """Both routers' accuracy and spend per query, averaged over the splits."""
    fold_table = outcomes if folds == "shared" else replace(outcomes, query_ids=outcomes.groups)
    per_split, fallbacks = [], {"ol": [], "cl": []}
    for split_s in split_settings(s):
        split = run_split(fold_table, x_ol, x_cl, split_s)
        _, acc_ol, cost_ol = realized_per_query(outcomes, split.open_loop.choice)
        _, acc_cl, cost_cl = realized_per_query(outcomes, split.closed_loop.choice)
        budget = np.array([split.budgets[int(f)] for f in split.folds])
        _, allowance = per_query_mean(budget, outcomes.query_ids)
        per_split.append((acc_ol, cost_ol, acc_cl, cost_cl, allowance))
        fallbacks["ol"] += split.open_loop.used_fallback
        fallbacks["cl"] += split.closed_loop.used_fallback
    acc_ol, cost_ol, acc_cl, cost_cl, allowance = np.mean(per_split, axis=0)
    return {
        "acc_ol": acc_ol,
        "acc_cl": acc_cl,
        "spend_ol": float(cost_ol.mean()),
        "spend_cl": float(cost_cl.mean()),
        "allowance": float(allowance.mean()),
        "spend_ok": bool(cost_cl.mean() <= allowance.mean()),
        "fallback_ol": float(np.mean(fallbacks["ol"])),
        "fallback_cl": float(np.mean(fallbacks["cl"])),
        "delta_info_per_split": [float((row[2] - row[0]).mean()) for row in per_split],
    }


def read(delta: dict, spend_ok: bool) -> str:
    """The reading fixed in docs/h1-new-templates.md before the first run."""
    lo, hi = delta["ci90"]
    if lo > 0:
        return "step 1 helps on new templates" if spend_ok else "not settled: a gain, but over the allowance"
    if -MARGIN < lo and hi < MARGIN:
        return "no gain of 3 points on new templates"
    return "not settled"


def analyze(outcomes: Outcomes, s: Settings, embedder: str = "hashing") -> dict:
    embed = get_embedder(embedder)
    x_ol, x_cl = query_features(outcomes.step1, embed), step1_features(outcomes.step1, embed)
    groups = group_per_query(outcomes.query_ids, outcomes.groups)
    contrast = partial(bootstrap_mean, n_boot=s.n_boot, seed=s.seed, groups=groups)

    runs = {folds: run(outcomes, x_ol, x_cl, s, folds) for folds in FOLDS}
    # What the query-only router loses when it has not seen the template: how much H1's folds helped it.
    seen_template = contrast(runs["shared"]["acc_ol"] - runs["new"]["acc_ol"])
    for r in runs.values():
        acc_ol, acc_cl = r["acc_ol"], r["acc_cl"]
        r["delta_info"] = contrast(acc_cl - acc_ol)
        r["acc_ol"], r["acc_cl"] = float(acc_ol.mean()), float(acc_cl.mean())

    table = fixed_arm_table(outcomes)
    return {
        "benchmark": outcomes.benchmark,
        "n_queries": int(len(groups)),
        "n_groups": int(len(np.unique(groups))),
        "largest_group": int(np.unique(groups, return_counts=True)[1].max()),
        "settings": vars(s) | {"embedder": embedder},
        "best_fixed_arm": {"name": best_fixed_arm(table), **table[best_fixed_arm(table)]},
        "folds": runs,
        "query_router_gain_from_seen_templates": seen_template,
        "reading": read(runs["new"]["delta_info"], runs["new"]["spend_ok"]),
    }


def format_report(r: dict) -> str:
    def ci(d: dict) -> str:
        return f"{pts(d['point'])} [{pts(d['ci90'][0])}, {pts(d['ci90'][1])}]"

    best = r["best_fixed_arm"]
    lines = [
        f"H1 on new templates, {r['benchmark']}: {r['n_queries']} queries in {r['n_groups']} groups "
        f"(largest {r['largest_group']}; learner={r['settings']['learner']}, "
        f"embedder={r['settings']['embedder']})",
        f"best fixed candidate: {best['name']}, {100 * best['acc']:.1f}% at {best['cost']:.0f} tokens",
        "",
        f"{'folds':<8}{'query only':>12}{'+ step 1':>10}{'Delta_info, 90% CI':>24}"
        f"{'spend / allowed':>20}{'fallback':>12}",
    ]
    for name, f in r["folds"].items():
        lines.append(
            f"{name:<8}{100 * f['acc_ol']:>11.1f}%{100 * f['acc_cl']:>9.1f}%{ci(f['delta_info']):>24}"
            f"{f['spend_cl']:>12.0f}/{f['allowance']:.0f}"
            f"{100 * f['fallback_ol']:>7.0f}/{100 * f['fallback_cl']:.0f}%"
        )
    return "\n".join(
        [
            *lines,
            "",
            "The 'shared' row must equal H1's result.",
            f"Having seen the template is worth {ci(r['query_router_gain_from_seen_templates'])} points "
            "to the query-only router",
            f"Reading (from 'new'): {r['reading']}",
        ]
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", nargs="+", required=True, help="Step1Record JSONL file(s)")
    ap.add_argument("--episodes", nargs="+", required=True, help="EpisodeRecord JSONL file(s)")
    ap.add_argument("--benchmark", help="needed only if the files hold several benchmarks")
    ap.add_argument("--learner", choices=["logistic", "gbdt"], default="logistic")
    ap.add_argument("--embedder", choices=["hashing", "sentence"], default="hashing")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    s = Settings(learner=args.learner, n_boot=args.boot, seed=args.seed, n_splits=args.splits)
    _, step1, episodes, _ = load(args.step1, args.episodes, args.benchmark)
    result = analyze(build_outcomes(step1, episodes, arm="branch"), s, args.embedder)
    print(format_report(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
