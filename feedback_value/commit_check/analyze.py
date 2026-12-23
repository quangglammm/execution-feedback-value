"""Analyze a commit-check run (items 1-4 and stopping rule from docs/commit-check-spec.md).

    python -m feedback_value.commit_check.analyze \
        --pauses results/commit_check_4b/pauses.jsonl \
        --episodes results/commit_check_4b/episodes.jsonl \
        --out results/commit_check_4b.json

Pass two runs (`--other-json`) to evaluate the joint 9B + 4B stopping rule.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from feedback_value.analysis.bootstrap import bootstrap_mean
from feedback_value.commit_check.records import CommitEpisodeRecord, PauseRecord, read_episodes, read_pauses
from feedback_value.h1.analyze import pts

CELL_NAMES = (
    ("A", False),
    ("A", True),
    ("B", False),
    ("B", True),
    ("C", False),
    ("C", True),
    ("D", False),
)


def cell_label(branch: str, undo: bool) -> str:
    return f"{branch}_{'undo' if undo else 'no_undo'}"


def _paired_contrast(
    by_query: dict[str, dict[tuple[str, bool], list[CommitEpisodeRecord]]],
    groups_by_query: dict[str, str],
    left: tuple[str, bool],
    right: tuple[str, bool],
    n_boot: int,
    seed: int,
) -> dict:
    qids = sorted(q for q, cells in by_query.items() if cells.get(left) and cells.get(right))
    if not qids:
        return {"skipped": "no queries have both cells"}
    l_acc = np.array([np.mean([e.correct for e in by_query[q][left]]) for q in qids])
    r_acc = np.array([np.mean([e.correct for e in by_query[q][right]]) for q in qids])
    l_tok = np.array([np.mean([e.tokens.total for e in by_query[q][left]]) for q in qids])
    r_tok = np.array([np.mean([e.tokens.total for e in by_query[q][right]]) for q in qids])
    groups = np.array([groups_by_query[q] for q in qids])
    return {
        **bootstrap_mean(l_acc - r_acc, n_boot, seed, groups),
        "left_acc": float(l_acc.mean()),
        "right_acc": float(r_acc.mean()),
        "left_tokens": float(l_tok.mean()),
        "right_tokens": float(r_tok.mean()),
        "token_diff": float((l_tok - r_tok).mean()),
    }


def _parts_breakdown(episodes: list[CommitEpisodeRecord], branch: str, undo: bool) -> dict:
    """Item 3: planned change wrong/right -> rejected -> ended right."""
    sub = [e for e in episodes if e.branch == branch and e.undo is undo]
    n_total = len(sub)
    wrong = [e for e in sub if e.planned_write_ok is False]
    right = [e for e in sub if e.planned_write_ok is True]
    unknown = [e for e in sub if e.planned_write_ok is None]

    def stats(items: list[CommitEpisodeRecord]) -> dict:
        rejected = [e for e in items if e.review_failed is True]
        passed = [e for e in items if e.review_failed is False]
        return {
            "n": len(items),
            "rejected": len(rejected),
            "reject_rate": float(len(rejected) / len(items)) if items else 0.0,
            "ended_right_after_reject": sum(e.correct for e in rejected),
            "ended_right_after_pass": sum(e.correct for e in passed),
            "undo_used_after_reject": sum(e.undo_calls > 0 for e in rejected),
            "undo_rate_after_reject": float(sum(e.undo_calls > 0 for e in rejected) / len(rejected))
            if rejected
            else 0.0,
        }

    all_rejected = [e for e in sub if e.review_failed is True]
    return {
        "n_episodes": n_total,
        "n_unknown_planned_ok": len(unknown),
        "planned_wrong_share": float(len(wrong) / (len(wrong) + len(right)))
        if (wrong or right)
        else None,
        "wrong": stats(wrong),
        "right": stats(right),
        "all_rejected": len(all_rejected),
        "undo_used_after_any_reject": sum(e.undo_calls > 0 for e in all_rejected),
        "undo_rate_after_any_reject": float(
            sum(e.undo_calls > 0 for e in all_rejected) / len(all_rejected)
        )
        if all_rejected
        else 0.0,
    }


def _mechanism_breakdown(
    pauses: list[PauseRecord], episodes: list[CommitEpisodeRecord]
) -> tuple[dict, dict, dict]:
    """Decompose B_no_undo - C_no_undo by mechanism, write kind, and C_undo usage."""
    p_by_key = {(p.query_id, p.pause_seed): p for p in pauses}
    idx = {(e.query_id, e.pause_seed, e.cont_seed, e.branch, e.undo): e for e in episodes}
    keys = sorted({(e.query_id, e.pause_seed, e.cont_seed) for e in episodes})

    buckets = {
        "wrong_both_rejected": [0, 0],
        "wrong_b_rejected_c_passed": [0, 0],
        "wrong_b_passed_c_rejected": [0, 0],
        "right_both_rejected": [0, 0],
        "right_one_sided_reject": [0, 0],
        "other": [0, 0],
    }
    by_kind_keys: dict[str, list[tuple[str, int, int]]] = defaultdict(list)

    for k in keys:
        p = p_by_key.get((k[0], k[1]))
        kind = (p.planned_write_kind if p is not None else None) or "unknown"
        by_kind_keys[kind].append(k)

        b = idx.get(k + ("B", False))
        c = idx.get(k + ("C", False))
        if b is None or c is None or b.correct == c.correct:
            continue
        col = 0 if b.correct else 1
        ok = b.planned_write_ok
        if ok is False:
            if b.review_failed and c.review_failed:
                name = "wrong_both_rejected"
            elif b.review_failed and not c.review_failed:
                name = "wrong_b_rejected_c_passed"
            elif not b.review_failed and c.review_failed:
                name = "wrong_b_passed_c_rejected"
            else:
                name = "other"
        elif ok is True:
            if b.review_failed and c.review_failed:
                name = "right_both_rejected"
            elif bool(b.review_failed) != bool(c.review_failed):
                name = "right_one_sided_reject"
            else:
                name = "other"
        else:
            name = "other"
        buckets[name][col] += 1

    mechanism = {
        name: {"b_wins": bw, "c_wins": cw, "net": bw - cw}
        for name, (bw, cw) in buckets.items()
    }

    def _rate(sub_k: list[tuple[str, int, int]], branch: str, undo: bool) -> float | None:
        vals = [idx[k + (branch, undo)].correct for k in sub_k if k + (branch, undo) in idx]
        return float(np.mean(vals)) if vals else None

    by_kind: dict[str, dict] = {}
    for kind in sorted(by_kind_keys):
        sub_k = by_kind_keys[kind]
        n = len(sub_k)
        a_r = _rate(sub_k, "A", False)
        b_r = _rate(sub_k, "B", False)
        c_r = _rate(sub_k, "C", False)
        cu_r = _rate(sub_k, "C", True)
        cu_used = sum(
            idx[k + ("C", True)].undo_calls > 0 for k in sub_k if k + ("C", True) in idx
        )
        by_kind[kind] = {
            "n_episodes": n,
            "a_no_undo": a_r,
            "b_no_undo": b_r,
            "c_no_undo": c_r,
            "c_undo": cu_r,
            "b_minus_c": (b_r - c_r) if (b_r is not None and c_r is not None) else None,
            "c_undo_used": cu_used,
        }

    called = [
        k
        for k in keys
        if k + ("C", True) in idx
        and idx[k + ("C", True)].review_failed
        and idx[k + ("C", True)].undo_calls > 0
    ]
    c_undo_when_called = {
        "n_episodes": len(called),
        "c_no_undo_correct": sum(idx[k + ("C", False)].correct for k in called if k + ("C", False) in idx),
        "c_undo_correct": sum(idx[k + ("C", True)].correct for k in called),
        "b_no_undo_correct": sum(idx[k + ("B", False)].correct for k in called if k + ("B", False) in idx),
    }
    return mechanism, by_kind, c_undo_when_called


def stopping_rule(b_minus_c_9b: float, b_minus_c_4b: float) -> str:
    """Exact pre-specified stopping rule from docs/commit-check-spec.md."""
    if b_minus_c_9b <= 0.0:
        return "drop_as_main_claim_continue_h1"
    if b_minus_c_9b < 0.02 or b_minus_c_4b <= 0.0:
        return "keep_h1_main_make_secondary"
    return "propose_as_main_question"


def analyze_commit_check(
    pauses: list[PauseRecord],
    episodes: list[CommitEpisodeRecord],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    n_pauses = len(pauses)
    reached = [p for p in pauses if p.reached_write]
    never_wrote = n_pauses - len(reached)

    groups_by_query: dict[str, str] = {}
    for p in pauses:
        groups_by_query.setdefault(p.query_id, p.group or p.query_id)
    for e in episodes:
        groups_by_query.setdefault(e.query_id, e.group or e.query_id)

    by_query: dict[str, dict[tuple[str, bool], list[CommitEpisodeRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for e in episodes:
        by_query[e.query_id][(e.branch, e.undo)].append(e)

    cells_summary = {}
    for branch, undo in CELL_NAMES:
        sub = [e for e in episodes if e.branch == branch and e.undo is undo]
        qids = sorted(q for q, c in by_query.items() if c.get((branch, undo)))
        acc_q = [float(np.mean([e.correct for e in by_query[q][(branch, undo)]])) for q in qids]
        tok_q = [float(np.mean([e.tokens.total for e in by_query[q][(branch, undo)]])) for q in qids]
        cells_summary[cell_label(branch, undo)] = {
            "n_episodes": len(sub),
            "n_queries": len(qids),
            "acc": float(np.mean(acc_q)) if acc_q else None,
            "tokens": float(np.mean(tok_q)) if tok_q else None,
            "reused_a_share": float(np.mean([e.reused_a for e in sub])) if sub else None,
            "undo_used_share": float(np.mean([e.undo_calls > 0 for e in sub])) if sub else None,
            "truncated_calls": sum(e.truncated_calls for e in sub),
            "n_calls": sum(e.n_calls for e in sub),
        }

    b_vs_c = _paired_contrast(by_query, groups_by_query, ("B", False), ("C", False), n_boot, seed)
    c_undo_vs_no = _paired_contrast(by_query, groups_by_query, ("C", True), ("C", False), n_boot, seed)
    b_undo_vs_no = _paired_contrast(by_query, groups_by_query, ("B", True), ("B", False), n_boot, seed)
    b_vs_a = _paired_contrast(by_query, groups_by_query, ("B", False), ("A", False), n_boot, seed)
    c_vs_a = _paired_contrast(by_query, groups_by_query, ("C", False), ("A", False), n_boot, seed)
    b_vs_d = _paired_contrast(by_query, groups_by_query, ("B", False), ("D", False), n_boot, seed)
    if "token_diff" in b_vs_d:
        b_vs_d["b_within_d_tokens"] = bool(b_vs_d["token_diff"] <= 0.0)

    parts = {
        cell_label(b, u): _parts_breakdown(episodes, b, u)
        for b in ("B", "C")
        for u in (False, True)
    }
    c_undo_rate = parts["C_undo"]["undo_rate_after_any_reject"]
    mechanism, by_kind, c_undo_when_called = _mechanism_breakdown(pauses, episodes)

    return {
        "n_pauses": n_pauses,
        "n_reached_write": len(reached),
        "n_never_wrote": never_wrote,
        "n_queries_reached_write": len({p.query_id for p in reached}),
        "cells": cells_summary,
        "main_b_minus_c_no_undo": b_vs_c,
        "cause_c_undo_minus_no_undo": c_undo_vs_no,
        "cause_b_undo_minus_no_undo": b_undo_vs_no,
        "cause_c_undo_rate_after_reject": c_undo_rate,
        "cause_test_informative": bool(c_undo_rate >= 0.20),
        "c_undo_when_called": c_undo_when_called,
        "b_minus_a_no_undo": b_vs_a,
        "c_minus_a_no_undo": c_vs_a,
        "b_minus_d_no_undo": b_vs_d,
        "parts": parts,
        "mechanism_b_minus_c_no_undo": mechanism,
        "by_write_kind": by_kind,
    }


def format_report(r: dict) -> str:
    lines = [
        f"Commit-check: {r['n_reached_write']}/{r['n_pauses']} pauses reached a write "
        f"({r['n_never_wrote']} never wrote, across {r['n_queries_reached_write']} queries)",
        "",
        f"{'cell':<14}{'n_ep':>6}{'acc':>8}{'tokens':>10}{'reused_A':>10}{'undo_used':>10}",
    ]
    for name, c in r["cells"].items():
        if c["acc"] is None:
            continue
        lines.append(
            f"  {name:<12}{c['n_episodes']:>6}{c['acc']:>8.3f}{c['tokens']:>10.0f}"
            f"{100*(c['reused_a_share'] or 0):>9.0f}%{100*(c['undo_used_share'] or 0):>9.0f}%"
        )

    def fmt_c(label: str, d: dict) -> str:
        if "skipped" in d:
            return f"  {label:<28} skipped ({d['skipped']})"
        lo, hi = d["ci90"]
        return (
            f"  {label:<28} {pts(d['point']):>6} pts   90% CI [{pts(lo):>5}, {pts(hi):>5}]"
            f"   tok diff {d['token_diff']:>+8.0f}"
        )

    lines += [
        "",
        "Key contrasts:",
        fmt_c("1. Main: B - C (no undo)", r["main_b_minus_c_no_undo"]),
        fmt_c("2a. Cause: C(undo) - C", r["cause_c_undo_minus_no_undo"]),
        fmt_c("2b. Cause: B(undo) - B", r["cause_b_undo_minus_no_undo"]),
        f"  2c. Undo rate after C reject: {100*r['cause_c_undo_rate_after_reject']:.1f}% "
        f"(informative >= 20%: {r['cause_test_informative']})",
        fmt_c("4a. B - A (no undo)", r["b_minus_a_no_undo"]),
        fmt_c("4b. C - A (no undo)", r["c_minus_a_no_undo"]),
        fmt_c("4c. B - D (no undo)", r["b_minus_d_no_undo"]),
        "",
        "3. Parts (planned change wrong/right -> rejected -> ended right):",
    ]
    for label in ("B_no_undo", "C_no_undo", "B_undo", "C_undo"):
        p = r["parts"][label]
        w, rg = p["wrong"], p["right"]
        lines.append(
            f"  {label:<10}: wrong {w['n']} "
            f"(rejected {w['rejected']}, fixed {w['ended_right_after_reject']}); "
            f"right {rg['n']} (rejected {rg['rejected']}, ended right {rg['ended_right_after_reject']})"
        )
    mech = r.get("mechanism_b_minus_c_no_undo") or {}
    if mech:
        lines += ["", "Mechanism decomposition of B - C (no undo, episode counts):"]
        for name, m in mech.items():
            if m["b_wins"] or m["c_wins"]:
                lines.append(
                    f"  {name:<28}: net {m['net']:+3d}  (B wins {m['b_wins']}, C wins {m['c_wins']})"
                )
    cu = r.get("c_undo_when_called") or {}
    if cu.get("n_episodes"):
        lines.append(
            f"  When C_undo called undo after reject (n={cu['n_episodes']}): "
            f"C={cu['c_no_undo_correct']}, C_undo={cu['c_undo_correct']}, B={cu['b_no_undo_correct']}"
        )
    by_kind = r.get("by_write_kind") or {}
    if by_kind:
        lines += ["", "By write kind (episode acc):"]
        for kind, k in by_kind.items():
            if k["b_minus_c"] is not None:
                lines.append(
                    f"  {kind:<18} (n={k['n_episodes']:>3}): A={k['a_no_undo']:.3f} B={k['b_no_undo']:.3f} "
                    f"C={k['c_no_undo']:.3f} B-C={k['b_minus_c']:+.3f} C_undo={k['c_undo']:.3f} "
                    f"(undo_used={k['c_undo_used']})"
                )
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pauses", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    pauses = list(read_pauses(args.pauses))
    episodes = list(read_episodes(args.episodes))
    result = analyze_commit_check(pauses, episodes, n_boot=args.boot, seed=args.seed)
    print(format_report(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
