"""H3 analysis: does environment observation beat agent-only text or compact uncertainty telemetry?

    python -m feedback_value.h3.analyze \
        --step1 results/h1-workbench-1/h1/workbench.step1.jsonl \
        --episodes results/h1-workbench-1/h1/workbench.episodes.jsonl \
        --out results/h3_workbench.json

Reuses the exact same CV splits, per-fold allowances B*, learners, and grouped bootstrap as H1,
without modifying `feedback_value/analysis/`. Side-call tokens (`p_true_tokens`, `probe_tokens`)
are charged to every policy that uses their features during both lambda tuning and spend checks.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.analysis.cv import assign_folds, group_per_query, per_query_mean
from feedback_value.analysis.features import (
    FLAGS,
    Embedder,
    get_embedder,
    hashing_embed,
    query_features,
    query_plus_uncertainty,
    step1_features,
    uncertainty_features,
)
from feedback_value.analysis.info_value import (
    RouterRun,
    Settings,
    fold_budgets,
    realized_per_query,
    run_router,
    split_settings,
)
from feedback_value.analysis.outcomes import Outcomes, build_outcomes
from feedback_value.h1.analyze import load, pts
from feedback_value.records import Step1Record


@dataclass(frozen=True)
class PolicySpec:
    name: str
    features: Callable[[Sequence[Step1Record]], np.ndarray]
    charge_fields: tuple[str, ...] = ()
    apply_headroom: bool = True


def query_plus_free_uncertainty(
    records: Sequence[Step1Record], embed: Embedder = hashing_embed
) -> np.ndarray:
    """Query + the 6 single-pass uncertainty features (no p_true, zero extra token cost)."""
    # 7 values + 7 missing flags; indices 6 and 13 are p_true and its missing indicator
    full_u = uncertainty_features(records, with_probe=False)
    keep = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    return np.hstack([query_features(records, embed), full_u[:, keep]])


def query_plus_probe_uncertainty(
    records: Sequence[Step1Record], embed: Embedder = hashing_embed
) -> np.ndarray:
    """Query + uncertainty + post-observation probe features (charged p_true_tokens + probe_tokens)."""
    return np.hstack([query_features(records, embed), uncertainty_features(records, with_probe=True)])


def query_plus_flags(records: Sequence[Step1Record], embed: Embedder = hashing_embed) -> np.ndarray:
    """Query + the 3 binary step-1 environment flags without observation text."""
    flags = np.array([[float(r.flags.get(name, False)) for name in FLAGS] for r in records])
    return np.hstack([query_features(records, embed), flags])


def charge_side_tokens(outcomes: Outcomes, charge_fields: tuple[str, ...]) -> tuple[Outcomes, float]:
    """Return a copy of `outcomes` with side-call tokens added to every candidate's cost."""
    if not charge_fields:
        return outcomes, 0.0
    extra = np.zeros(len(outcomes), dtype=float)
    for field in charge_fields:
        extra += np.array(
            [getattr(r, field).total if getattr(r, field) is not None else 0.0 for r in outcomes.step1],
            dtype=float,
        )
    return replace(outcomes, cost=outcomes.cost + extra[:, None]), float(extra.mean())


def default_specs(embed: Embedder) -> list[PolicySpec]:
    return [
        PolicySpec("pi_ol", partial(query_features, embed=embed), (), apply_headroom=False),
        PolicySpec("full", partial(step1_features, embed=embed, with_observation=True), ()),
        PolicySpec("no_obs", partial(step1_features, embed=embed, with_observation=False), ()),
        PolicySpec("uncertainty", partial(query_plus_uncertainty, embed=embed), ("p_true_tokens",)),
        PolicySpec("uncertainty_free", partial(query_plus_free_uncertainty, embed=embed), ()),
        PolicySpec(
            "uncertainty_probe",
            partial(query_plus_probe_uncertainty, embed=embed),
            ("p_true_tokens", "probe_tokens"),
        ),
        PolicySpec("query_plus_flags", partial(query_plus_flags, embed=embed), ()),
    ]


CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("full_vs_ol", "full", "pi_ol"),
    ("no_obs_vs_ol", "no_obs", "pi_ol"),
    ("uncertainty_vs_ol", "uncertainty", "pi_ol"),
    ("uncertainty_free_vs_ol", "uncertainty_free", "pi_ol"),
    ("uncertainty_probe_vs_ol", "uncertainty_probe", "pi_ol"),
    ("flags_vs_ol", "query_plus_flags", "pi_ol"),
    ("full_vs_no_obs", "full", "no_obs"),
    ("full_vs_uncertainty", "full", "uncertainty"),
    ("no_obs_vs_uncertainty", "no_obs", "uncertainty"),
    ("probe_vs_uncertainty", "uncertainty_probe", "uncertainty"),
    ("flags_vs_full", "query_plus_flags", "full"),
)


def run_h3(
    outcomes: Outcomes,
    s: Settings,
    embedder: str = "hashing",
    specs: list[PolicySpec] | None = None,
) -> dict:
    """Evaluate all H3 feature sets on the exact same CV splits and per-fold B* allowances."""
    embed = get_embedder(embedder)
    specs = specs or default_specs(embed)
    spec_by_name = {spec.name: spec for spec in specs}
    if "pi_ol" not in spec_by_name:
        raise ValueError("specs must include 'pi_ol'")

    features = {spec.name: spec.features(outcomes.step1) for spec in specs}
    charged = {spec.name: charge_side_tokens(outcomes, spec.charge_fields) for spec in specs}

    # Exact same folds and per-fold B* as H1 (from uncharged open-loop router)
    splits_meta = []
    runs_by_policy: dict[str, list[RouterRun]] = {spec.name: [] for spec in specs}
    per_split_acc: dict[str, list[np.ndarray]] = {spec.name: [] for spec in specs}
    per_split_cost: dict[str, list[np.ndarray]] = {spec.name: [] for spec in specs}
    per_split_allowance: list[np.ndarray] = []
    ids = None

    for split_s in split_settings(s):
        folds = assign_folds(outcomes.query_ids, split_s.n_folds, split_s.seed)
        budgets = fold_budgets(outcomes, features["pi_ol"], folds, split_s)
        cl_budgets = {f: (1.0 - split_s.headroom) * b for f, b in budgets.items()}
        fold_budget = np.array([budgets[int(f)] for f in folds])
        q_ids, allowance = per_query_mean(fold_budget, outcomes.query_ids)
        ids = q_ids
        per_split_allowance.append(allowance)
        splits_meta.append(budgets)

        for spec in specs:
            pol_outcomes, _ = charged[spec.name]
            pol_budgets = cl_budgets if spec.apply_headroom else budgets
            run = run_router(pol_outcomes, features[spec.name], folds, pol_budgets, split_s)
            runs_by_policy[spec.name].append(run)
            _, acc, cost = realized_per_query(pol_outcomes, run.choice)
            per_split_acc[spec.name].append(acc)
            per_split_cost[spec.name].append(cost)

    allowance_mean = np.mean(per_split_allowance, axis=0)
    mean_acc = {name: np.mean(per_split_acc[name], axis=0) for name in spec_by_name}
    mean_cost = {name: np.mean(per_split_cost[name], axis=0) for name in spec_by_name}
    groups = group_per_query(outcomes.query_ids, outcomes.groups)

    policies_summary = {}
    for spec in specs:
        name = spec.name
        runs = runs_by_policy[name]
        _, mean_side_tokens = charged[name]
        spend = float(mean_cost[name].mean())
        ol_spend = float(mean_cost["pi_ol"].mean())
        policies_summary[name] = {
            "n_features": int(features[name].shape[1]),
            "charge_fields": list(spec.charge_fields),
            "mean_side_tokens": mean_side_tokens,
            "acc": float(mean_acc[name].mean()),
            "spend": spend,
            "spend_ok": bool(spend <= float(allowance_mean.mean())),
            "extra_spend_vs_ol": float(spend / ol_spend - 1.0),
            "fallback_share": float(np.mean([run.used_fallback for run in runs])),
            "lam_per_split_and_fold": [run.lam for run in runs],
            "fallback_per_split_and_fold": [run.used_fallback for run in runs],
        }

    contrasts_summary = {}
    for cname, left, right in CONTRASTS:
        if left not in mean_acc or right not in mean_acc:
            continue
        diff = mean_acc[left] - mean_acc[right]
        per_split = [
            float((a - b).mean())
            for a, b in zip(per_split_acc[left], per_split_acc[right], strict=True)
        ]
        contrasts_summary[cname] = {
            "left": left,
            "right": right,
            **bootstrap_mean(diff, s.n_boot, s.seed, groups),
            "per_split": per_split,
        }

    return {
        "benchmark": outcomes.benchmark,
        "candidates": list(outcomes.candidates),
        "n_queries": int(len(ids)) if ids is not None else 0,
        "n_instances": len(outcomes),
        "n_incomplete_instances_dropped": outcomes.n_incomplete,
        "settings": vars(s) | {"embedder": embedder},
        "allowance": float(allowance_mean.mean()),
        "policies": policies_summary,
        "contrasts": contrasts_summary,
    }


def format_report(r: dict) -> str:
    lines = [
        f"H3 on {r['benchmark']}: {r['n_queries']} queries, {r['n_instances']} instances "
        f"(learner={r['settings']['learner']}, embedder={r['settings']['embedder']})",
        f"allowance B* = {r['allowance']:.0f} tokens",
        "",
        f"{'policy':<20}{'dims':>6}{'acc':>8}{'spend':>10}{'side_tok':>10}{'ok':>6}{'fb':>6}{'vs_OL':>8}",
    ]
    for name, p in r["policies"].items():
        lines.append(
            f"  {name:<18}{p['n_features']:>6}{p['acc']:>8.3f}{p['spend']:>10.0f}"
            f"{p['mean_side_tokens']:>10.0f}{str(p['spend_ok']):>6}{100*p['fallback_share']:>5.0f}%"
            f"{100*p['extra_spend_vs_ol']:>+7.1f}%"
        )
    lines += ["", "Paired contrasts (points, 90% CI, one-sided 95% LB):"]
    for cname, c in r["contrasts"].items():
        lo, hi = c["ci90"]
        lines.append(
            f"  {cname:<26} {pts(c['point']):>6}   90% CI [{pts(lo):>5}, {pts(hi):>5}]"
            f"   LB {pts(c['lower95_one_sided']):>5}"
            f"   splits [{pts(min(c['per_split'])):>5}, {pts(max(c['per_split'])):>5}]"
        )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", nargs="+", required=True, help="Step1Record JSONL file(s)")
    ap.add_argument("--episodes", nargs="+", required=True, help="EpisodeRecord JSONL file(s)")
    ap.add_argument("--benchmark", help="needed only if the files hold several benchmarks")
    ap.add_argument("--learner", choices=["logistic", "gbdt"], default="logistic")
    ap.add_argument("--embedder", choices=["hashing", "sentence"], default="hashing")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/h3_workbench.json")
    args = ap.parse_args(argv)

    s = Settings(args.learner, args.folds, args.inner_folds, args.boot, args.seed, args.splits)
    name, step1, episodes, n_injected = load(args.step1, args.episodes, args.benchmark)
    branch = build_outcomes(step1, episodes, arm="branch")
    result = run_h3(branch, s, embedder=args.embedder)
    result["n_fault_injected_records_ignored"] = n_injected

    print(format_report(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
