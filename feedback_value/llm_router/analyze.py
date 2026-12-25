"""Does step 1 help when a language model reads it? The analysis, run once per benchmark and reading model.

    python -m feedback_value.llm_router.analyze \
        --step1 results/h1-musique-1/h1/musique.step1.jsonl \
        --episodes results/h1-musique-1/h1/musique.episodes.jsonl \
        --reads results/llm_router_4b/musique.jsonl --control results/llm_router_4b/control.json \
        --out results/llm_router_4b/musique.json

The rules are in docs/llm-router.md. MuSiQue with the 4B model decides; the rest is reported beside it.
Refuses to run if the control failed. WorkBench has no control of its own, so there it can never end as
null_bound.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per process; must be set before numpy loads

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from feedback_value.analysis.decision import decide  # noqa: E402
from feedback_value.analysis.features import query_features  # noqa: E402
from feedback_value.analysis.info_value import Settings  # noqa: E402
from feedback_value.analysis.outcomes import Outcomes, best_fixed_arm, fixed_arm_table  # noqa: E402
from feedback_value.analysis.policies import realized  # noqa: E402
from feedback_value.h1.analyze import pts  # noqa: E402
from feedback_value.llm_router.prompt import parse_answer  # noqa: E402
from feedback_value.llm_router.records import ReadRecord, read, select  # noqa: E402
from feedback_value.llm_router.routers import (  # noqa: E402
    Allowance,
    Reads,
    compare,
    h1_allowance,
    load_outcomes,
    null_scores,
    pick_shares,
    route,
    route_reads,
    to_reads,
)
from feedback_value.records import CANDIDATES  # noqa: E402

N_SHUFFLES = 199  # the real gain must be among the 10 largest of 200: a one-sided 5% test
MOSTLY_FALLBACK = 0.5  # above this share of folds, a null is about the fallback, not about step 1

# ------------------------------------------------------------------ the shuffle test


def null_gain(
    outcomes: Outcomes, without: Reads, with_step1: Reads, acc_without: np.ndarray, allowance: Allowance,
    s: Settings, draw: int,
) -> float:  # fmt: skip
    """Delta_info on the real outcomes when step 1 says nothing about its own query."""
    scores = null_scores(without.scores, with_step1.scores, np.random.default_rng(draw))
    routed = route_reads(outcomes, scores, with_step1.tokens, allowance, s)
    return float((routed.acc - acc_without).mean())


def shuffle_test(gain: float, one, without: Reads, with_step1: Reads, n: int, workers: int) -> dict:
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            gains = list(pool.map(one, range(n)))
    else:
        gains = [one(draw) for draw in range(n)]
    p = (1 + sum(g >= gain for g in gains)) / (n + 1)
    spread = [
        null_scores(without.scores, with_step1.scores, np.random.default_rng(d)).var(axis=0).sum()
        for d in range(n)
    ]
    return {
        "p": p,
        "passed": bool(p <= 0.05),
        "mean": float(np.mean(gains)),
        "variance_vs_real": float(np.mean(spread) / with_step1.scores.var(axis=0).sum()),
        "gains": gains,
    }


# ------------------------------------------------------------------ verdict and reading


def judge(delta: dict, spend_ok: bool, control_passed: bool | None, shuffled: dict) -> dict:
    """H1's rule. A gain must also pass the shuffle test; if it fails, it is inconclusive and never a null."""
    decision = decide(delta, spend_ok, control_passed)
    if decision["supported"] and not shuffled["passed"]:
        decision |= {"verdict": "inconclusive", "supported": False, "null_bound": False}
    return decision


def reading(decision: dict, fallback_share: float, not_clearly_above: list[str]) -> str:
    """What the verdict lets us say, fixed in docs/llm-router.md before the run."""
    mostly_fallback = fallback_share > MOSTLY_FALLBACK
    if decision["verdict"] == "supported":
        text = "step 1 helps when a language model reads it (exploratory)"
        if not_clearly_above:
            text += f"; but it is not clearly above {', '.join(not_clearly_above)}"
        if mostly_fallback:
            text += "; it fell back in most folds, so the gain may come from the other router doing badly"
        return text
    if decision["verdict"] == "inconclusive":
        return "not settled: LLM routers stay an open limit"
    if mostly_fallback:
        return "null, but mostly because the router with step 1 fell back to a fixed candidate"
    return "no gain found for a router that reads step 1 with this model either"


# ------------------------------------------------------------------ routers without training


def skill(outcomes: Outcomes, choice: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Accuracy minus what the same mix of candidates gives when dealt out at random.

    `weights` is (draws, queries): how often each bootstrap draw holds each query. One value per draw.
    """
    n = weights.sum(axis=1)
    picked = np.eye(len(outcomes.candidates))[choice]
    accuracy = weights @ realized(outcomes.acc, choice) / n
    mix, means = weights @ picked / n[:, None], weights @ outcomes.acc / n[:, None]
    return accuracy - (mix * means).sum(axis=1)


def group_weights(groups: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """The same draws as `bootstrap_mean`, as the number of times each query is drawn."""
    _, group_of = np.unique(groups, return_inverse=True)
    n_groups = group_of.max() + 1
    draws = np.random.default_rng(seed).integers(0, n_groups, size=(n_boot, n_groups))
    counts = np.array([np.bincount(row, minlength=n_groups) for row in draws])
    return counts[:, group_of].astype(float)


def untrained(
    outcomes: Outcomes, choices: dict[str, np.ndarray], tokens: dict[str, np.ndarray], s: Settings
) -> dict:
    """The model's own choice, "without" and "with" step 1. B* is not enforced, so skill is reported too."""
    once, weights = np.ones((1, len(outcomes))), group_weights(outcomes.groups, s.n_boot, s.seed)
    result = {
        name: {
            "acc": float(realized(outcomes.acc, choice).mean()),
            "spend": float((realized(outcomes.cost, choice) + tokens[name]).mean()),
            "skill": float(skill(outcomes, choice, once)[0]),
            "picks": pick_shares(choice),
        }
        for name, choice in choices.items()
    }
    acc = {name: realized(outcomes.acc, choice) for name, choice in choices.items()}
    gains = skill(outcomes, choices["with"], weights) - skill(outcomes, choices["without"], weights)
    lo, hi = np.percentile(gains, [5, 95])
    return result | {
        "delta": compare(outcomes, acc["with"], acc["without"], s),
        "delta_skill": {
            "point": result["with"]["skill"] - result["without"]["skill"],
            "ci90": [float(lo), float(hi)],
        },
        "changed_by_step1": float(np.mean(choices["with"] != choices["without"])),
    }


def written_choice(records: list[ReadRecord]) -> tuple[np.ndarray, int]:
    """(chosen candidate per query, how many replies had no answer line and so count as `alone`)."""
    parsed = [parse_answer(r.text) for r in records]
    fallback = CANDIDATES.index("alone")
    return np.array([fallback if k is None else k for k in parsed]), sum(k is None for k in parsed)


# ------------------------------------------------------------------ the analysis


def simpler_choices(outcomes: Outcomes, allowance: Allowance, s: Settings) -> dict[str, dict]:
    """What a router should beat: H1's query-only router and the best fixed candidates."""
    table = fixed_arm_table(outcomes)
    affordable = {name: row for name, row in table.items() if row["cost"] <= allowance.mean}
    pi_ol = route(outcomes, query_features(outcomes.step1), 0.0, allowance, s, headroom=0.0)  # as in H1
    rows = {"H1's query-only router": {"acc": pi_ol.acc, "cost": pi_ol.cost}}
    for label, arms in (("best fixed within B*", affordable), ("best fixed at any price", table)):
        if arms:
            name = best_fixed_arm(arms)
            k = outcomes.candidates.index(name)
            rows[f"{label} ({name})"] = {"acc": outcomes.acc[:, k], "cost": outcomes.cost[:, k]}
    return rows


def analyze(
    outcomes: Outcomes,
    without: Reads,
    with_step1: Reads,
    written: dict[str, list[ReadRecord]] | None = None,
    control_passed: bool | None = None,
    s: Settings | None = None,
    n_shuffles: int = N_SHUFFLES,
    workers: int = 1,
) -> dict:
    s = s or Settings()
    allowance = h1_allowance(outcomes, s)
    ol = route_reads(outcomes, without.scores, without.tokens, allowance, s)
    cl = route_reads(outcomes, with_step1.scores, with_step1.tokens, allowance, s)
    delta = compare(outcomes, cl.acc, ol.acc, s)
    spend_ok = bool(cl.cost.mean() <= allowance.mean)

    one = partial(null_gain, outcomes, without, with_step1, ol.acc, allowance, s)
    shuffled = shuffle_test(delta["point"], one, without, with_step1, n_shuffles, workers)
    decision = judge(delta, spend_ok, control_passed, shuffled)

    simple = simpler_choices(outcomes, allowance, s)
    versus = {
        name: {
            "acc": float(row["acc"].mean()),
            "spend": float(row["cost"].mean()),
            "with_step1_minus_this": compare(outcomes, cl.acc, row["acc"], s),
            "without_step1_minus_this": compare(outcomes, ol.acc, row["acc"], s),
        }
        for name, row in simple.items()
    }
    not_above = [n for n, v in versus.items() if v["with_step1_minus_this"]["lower95_one_sided"] <= 0]

    result = {
        "benchmark": outcomes.step1[0].benchmark,
        "n_queries": len(outcomes),
        "settings": vars(s),
        "allowance": allowance.mean,
        "without_step1": ol.summary() | {"call_tokens": float(without.tokens.mean())},
        "with_step1": cl.summary() | {"call_tokens": float(with_step1.tokens.mean())},
        "replies_without_numbers": {
            "without": without.n_without_numbers,
            "with": with_step1.n_without_numbers,
        },
        "same_choice_share": float(
            np.mean([np.mean(a.choice == b.choice) for a, b in zip(ol.runs, cl.runs, strict=True)])
        ),
        "delta_info": delta,
        "spend_ok": spend_ok,
        "extra_spend": float(cl.cost.mean() / ol.cost.mean() - 1),
        "shuffled_step1": shuffled,
        "simpler_choices": versus,
        "decision": decision,
        "reading": reading(decision, cl.summary()["fallback_share"], not_above),
        "first_choice": untrained(
            outcomes,
            {"without": without.logprobs.argmax(axis=1), "with": with_step1.logprobs.argmax(axis=1)},
            {"without": without.tokens, "with": with_step1.tokens},
            s,
        ),
    }
    if written:
        parsed = {name: written_choice(records) for name, records in written.items()}
        tokens = {
            name: np.array([r.tokens.total for r in records], float) for name, records in written.items()
        }
        result["write_first"] = untrained(outcomes, {n: c for n, (c, _) in parsed.items()}, tokens, s) | {
            "replies_without_answer": {name: missing for name, (_, missing) in parsed.items()}
        }
    return result


def format_report(r: dict) -> str:
    def show(d: dict) -> str:
        return f"{pts(d['point'])} points   90% CI [{pts(d['ci90'][0])}, {pts(d['ci90'][1])}]"

    lines = [
        f"LLM router on {r['benchmark']} ({r.get('model', '?')}): {r['n_queries']} queries, "
        f"B* = {r['allowance']:.0f} tokens",
        "",
        f"{'':<42}{'acc':>8}{'tokens':>10}{'fallback':>10}",
    ]
    for name in ("without_step1", "with_step1"):
        p = r[name]
        lines.append(f"  {name:<40}{p['acc']:>8.3f}{p['spend']:>10.0f}{p['fallback_share']:>10.0%}")
    for name, v in r["simpler_choices"].items():
        lines.append(f"  {name:<40}{v['acc']:>8.3f}{v['spend']:>10.0f}")
    shuffled = r["shuffled_step1"]
    lines += [
        "",
        f"Delta_info:                  {show(r['delta_info'])}",
        f"  with step 1 made useless:  {pts(shuffled['mean'])} points on average, p = {shuffled['p']:.3f}; "
        f"its scores vary {shuffled['variance_vs_real']:.2f} times as much as the real ones",
        f"spend rule (within B*): {r['spend_ok']}; step 1 costs {100 * r['extra_spend']:+.0f}% tokens",
        f"both routers pick the same candidate for {r['same_choice_share']:.0%} of the queries",
        "",
        "with step 1, minus:",
        *(f"  {name:<40}{show(v['with_step1_minus_this'])}" for name, v in r["simpler_choices"].items()),
        "",
        f"verdict: {r['decision']['verdict']}",
        f"reading: {r['reading']}",
        "",
        "without training, reported beside:",
    ]
    for name in ("first_choice", "write_first"):
        if name in r:
            u = r[name]
            lines += [
                f"  {name}: {u['without']['acc']:.3f} -> {u['with']['acc']:.3f} with step 1, tokens "
                f"{u['without']['spend']:.0f} -> {u['with']['spend']:.0f}, "
                f"step 1 changes {u['changed_by_step1']:.0%} of the picks",
                f"    accuracy  {show(u['delta'])}",
                f"    skill     {show(u['delta_skill'])}",
            ]
    return "\n".join(lines)


def load_control(path: str, model: str, prompt: str, s: Settings) -> dict:
    """The control of the same model, prompt and settings, which must have passed."""
    control = json.loads(Path(path).read_text())
    theirs = (control["model"], control["prompt_hash"], control["settings"])
    if theirs != (model, prompt, vars(s)):
        raise SystemExit(f"{path} tested {theirs}, these answers are from {(model, prompt, vars(s))}")
    if not control["passed"]:
        raise SystemExit("the control failed, so the real analysis is not run (docs/llm-router.md)")
    return {k: v for k, v in control.items() if k != "draws"}  # they stay in the control's own file


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--reads", required=True, help="the reading model's answers on the same first steps")
    ap.add_argument("--control", required=True, help="result of feedback_value.llm_router.control")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    s = Settings()
    outcomes = load_outcomes(args.step1, args.episodes)
    ids, saved = list(outcomes.query_ids), list(read(args.reads))

    def pick(ask: str) -> dict[str, list[ReadRecord]]:
        return {
            name: select(saved, ids, ask=ask, sees_step1=sees, fault_injected=False)
            for name, sees in (("without", False), ("with", True))
        }

    scored = pick("score")
    written = pick("write") if any(r.ask == "write" for r in saved) else None
    sources = {(r.model, r.prompt_hash) for r in saved}
    if len(sources) != 1:
        raise SystemExit(f"{args.reads} mixes several models or prompts")
    ((model, prompt),) = sources
    control = load_control(args.control, model, prompt, s)
    has_control = control["benchmark"] == outcomes.step1[0].benchmark
    result = analyze(
        outcomes,
        to_reads(scored["without"]),
        to_reads(scored["with"]),
        written,
        control_passed=True if has_control else None,
        s=s,
        n_shuffles=N_SHUFFLES,
        workers=args.workers,
    ) | {"model": model, "prompt_hash": prompt, "control": control if has_control else None}
    print(format_report(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
