"""H1 analysis: does looking at step 1 beat routing from the query, at matched tokens?

    python -m feedback_value.h1.analyze \
        --step1 results/workbench/step1.jsonl --episodes results/workbench/episodes.jsonl \
        [--control results/h1/control.json] --out results/h1_workbench.json

The steps below follow the order in which one would reason about the question.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from feedback_value.analysis.decision import decide
from feedback_value.analysis.features import get_embedder, query_features, step1_features
from feedback_value.analysis.info_value import (
    InfoValue,
    Settings,
    measure_closed_loop_gap,
    measure_info_value,
)
from feedback_value.analysis.outcomes import (
    best_fixed_arm,
    build_outcomes,
    fixed_arm_table,
    routing_gain,
    single_benchmark,
)
from feedback_value.records import read_episodes, read_step1


def load(step1_paths, episode_paths, benchmark=None):
    """Read records, drop fault-injected ones from the main analysis, keep one benchmark."""
    step1 = [r for p in step1_paths for r in read_step1(p)]
    episodes = [e for p in episode_paths for e in read_episodes(p)]
    n_injected = sum(r.fault_injected for r in step1)
    step1 = [r for r in step1 if not r.fault_injected]
    episodes = [e for e in episodes if not e.fault_injected]
    name, step1, episodes = single_benchmark(step1, episodes, benchmark)
    return name, step1, episodes, n_injected


def summarize_policy(info: InfoValue, which: str) -> dict:
    runs = [split.open_loop if which == "ol" else split.closed_loop for split in info.splits]
    acc = info.acc_ol if which == "ol" else info.acc_cl
    cost = info.cost_ol if which == "ol" else info.cost_cl
    return {
        "acc": float(acc.mean()),
        "spend": float(cost.mean()),
        "lam_per_split_and_fold": [run.lam for run in runs],
        "fallback_per_split_and_fold": [run.used_fallback for run in runs],
        "fallback_share": float(np.mean([run.used_fallback for run in runs])),
    }


def run_pipeline(step1, episodes, s: Settings, embedder: str, benchmark: str) -> dict:
    """Outcome table -> features -> policies -> matched budget -> CV evaluation."""
    branch = build_outcomes(step1, episodes, arm="branch")
    embed = get_embedder(embedder)
    ol_features = partial(query_features, embed=embed)
    cl_features = partial(step1_features, embed=embed)

    info = measure_info_value(branch, ol_features, cl_features, s)
    table = fixed_arm_table(branch)

    result = {
        "benchmark": benchmark,
        "candidates": list(branch.candidates),
        "n_queries": int(len(info.query_ids)),
        "n_instances": len(branch),
        "n_incomplete_instances_dropped": branch.n_incomplete,
        "settings": vars(s) | {"embedder": embedder},
        "fixed_arms": table,
        "best_fixed_arm": best_fixed_arm(table),
        "perfect_routing": routing_gain(branch, s.n_boot, s.seed),
        "pi_ol": summarize_policy(info, "ol"),
        "pi_cl": summarize_policy(info, "cl"),
        "budget_B_star_per_split_and_fold": [list(split.budgets.values()) for split in info.splits],
        "delta_info": info.delta,
        "delta_info_per_split": info.delta_per_split,
        "allowance": float(info.allowance.mean()),
        "spend_ok": info.spend_ok,
        "extra_spend_vs_ol": info.extra_spend,
    }

    native = build_outcomes(step1, episodes, arm="native", candidates=branch.candidates)
    if len(native) == 0:
        result["delta_cl"] = {"skipped": "no native-arm episodes"}
    else:
        result["delta_cl"] = measure_closed_loop_gap(info, branch, native, ol_features, s)
    return result


def load_control(path: str | None, s: Settings, embedder: str) -> dict | None:
    """The positive control's result (h1/control.py). It must have tested the same analysis as this one."""
    if path is None:
        return None
    control = json.loads(Path(path).read_text())
    ours = vars(s) | {"embedder": embedder}
    if control["settings"] != ours:
        raise SystemExit(f"{path} tested other settings: {control['settings']}, this analysis uses {ours}")
    return {k: v for k, v in control.items() if k not in ("planted", "null")}  # the draws stay in its file


def analyze(args) -> dict:
    s = Settings(args.learner, args.folds, args.inner_folds, args.boot, args.seed, args.splits)
    name, step1, episodes, n_injected = load(args.step1, args.episodes, args.benchmark)
    result = run_pipeline(step1, episodes, s, args.embedder, name)
    result["n_fault_injected_records_ignored"] = n_injected

    control = load_control(args.control, s, args.embedder)
    result["positive_control"] = control
    result["decision"] = decide(
        result["delta_info"], result["spend_ok"], None if control is None else control["passed"]
    )
    return result


def pts(x: float) -> str:
    return f"{100 * x:+.1f}"


def format_routing_gain(perfect: dict) -> str:
    upper = f"at most {pts(perfect['same_seed_upper_limit'])} (picked and scored on the same seeds)"
    if "gain" not in perfect:
        return f"perfect routing over the best fixed arm: {upper}; split-seed estimate {perfect['skipped']}"
    low, high = perfect["gain"]["ci90"]
    return (
        f"perfect routing over the best fixed arm: {pts(perfect['gain']['point'])} points"
        f"   90% CI [{pts(low)}, {pts(high)}]   {upper}"
    )


def format_report(r: dict) -> str:
    d, dec = r["delta_info"], r["decision"]
    lines = [
        f"H1 on {r['benchmark']}: {r['n_queries']} queries, {r['n_instances']} instances, "
        f"candidates {', '.join(r['candidates'])}",
        "",
        f"{'policy':<18}{'acc':>8}{'tokens':>10}",
    ]
    for name, row in r["fixed_arms"].items():
        lines.append(f"  fixed {name:<12}{row['acc']:>8.3f}{row['cost']:>10.0f}")
    perfect = r["perfect_routing"]
    if "gain" in perfect:
        lines.append(f"  oracle{'':<11}{perfect['oracle_acc']:>8.3f}{perfect['oracle_cost']:>10.0f}")
    lines += [
        f"  pi_OL{'':<12}{r['pi_ol']['acc']:>8.3f}{r['pi_ol']['spend']:>10.0f}",
        f"  pi_CL{'':<12}{r['pi_cl']['acc']:>8.3f}{r['pi_cl']['spend']:>10.0f}",
        "",
        f"best fixed arm: {r['best_fixed_arm']}",
        format_routing_gain(perfect),
        f"folds where the learned router lost to a fixed arm and was not used: "
        f"pi_OL {r['pi_ol']['fallback_share']:.0%}, pi_CL {r['pi_cl']['fallback_share']:.0%}",
        f"Delta_info = {pts(d['point'])} points   one-sided 95% lower bound {pts(d['lower95_one_sided'])}"
        f"   90% CI [{pts(d['ci90'][0])}, {pts(d['ci90'][1])}]",
        f"averaged over {len(r['delta_info_per_split'])} splits (alone they give "
        f"{pts(min(r['delta_info_per_split']))} to {pts(max(r['delta_info_per_split']))}), "
        f"resampled {d['n_groups']} groups of related queries",
        f"spend rule (pi_CL within the allowance B* = {r['allowance']:.0f}): {r['spend_ok']}"
        f"   pi_CL spent {100 * r['extra_spend_vs_ol']:+.0f}% vs pi_OL",
    ]
    cl = r["delta_cl"]
    if "skipped" in cl:
        lines.append(f"Delta_CL skipped: {cl['skipped']}")
    else:
        lines.append(
            f"Delta_CL = {pts(cl['point'])} points   lower bound {pts(cl['lower95_one_sided'])}"
            f"   native router spent {cl['spend_native_router']:.0f} vs pi_CL {cl['spend_cl']:.0f}"
        )
    pc = r["positive_control"]
    if pc is None:
        lines.append("positive control: not run (a null cannot be called a bound)")
    else:
        lines.append(
            f"positive control: {pts(pc['planted_value'])} points planted, found in {pc['found']} of "
            f"{pc['n_draws']} draws, false alarms in {pc['false_alarms']}, passed={pc['passed']}"
        )
    lines += ["", f"verdict: {dec['verdict']}  (practically meaningful: {dec['practically_meaningful']})"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", nargs="+", required=True, help="Step1Record JSONL file(s)")
    ap.add_argument("--episodes", nargs="+", required=True, help="EpisodeRecord JSONL file(s)")
    ap.add_argument("--control", help="result of the positive control (feedback_value.h1.control --out)")
    ap.add_argument("--benchmark", help="needed only if the files hold several benchmarks")
    ap.add_argument("--learner", choices=["logistic", "gbdt"], default="logistic")
    ap.add_argument("--embedder", choices=["hashing", "sentence"], default="hashing")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--splits", type=int, default=10, help="cross-validation splits to average over")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/h1_workbench.json")
    args = ap.parse_args(argv)

    result = analyze(args)
    print(format_report(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
