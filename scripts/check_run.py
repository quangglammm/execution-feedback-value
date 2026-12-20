"""Is a run complete and clean? Says nothing about accuracy, so it can be read before the analysis is frozen.

    uv run python scripts/check_run.py --config configs/h1_workbench.yaml

Reads the records the config points at (or --step1/--episodes, for a downloaded copy). Fails if an episode is
missing or if 0.5% or more of the calls in an arm hit the max_tokens guard.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from feedback_value.records import read_episodes, read_step1

TRUNCATION_LIMIT = 0.005


def expected_episodes(cfg: dict, query_ids: list[str]) -> set[tuple]:
    """Every (query, arm, candidate, seed, step-1 seed) the config asks for."""
    keys = set()
    for q in query_ids:
        for c in cfg["candidates"]:
            if "branch" in cfg["arms"]:
                branch = [(r, s1) for r in range(cfg["seeds"]) for s1 in range(cfg.get("step1_seeds", 1))]
                keys |= {(q, "branch", c, r, s1) for r, s1 in branch}
            if "native" in cfg["arms"]:
                keys |= {(q, "native", c, r, None) for r in range(cfg["native_seeds"])}
    return keys


def check(cfg: dict, query_ids: list[str], step1: list, episodes: list) -> tuple[list[str], bool]:
    """(lines to print, whether the run is complete and clean)."""
    expected = expected_episodes(cfg, query_ids)
    seen = Counter((e.query_id, e.arm, e.candidate, e.seed, e.step1_seed) for e in episodes)
    missing = expected - set(seen)
    unexpected = set(seen) - expected
    repeated = [k for k, n in seen.items() if n > 1]
    ok = not (missing or unexpected or repeated)
    lines = [
        f"{len(episodes)} episodes of {len(expected)}, {len(step1)} step-1 records",
        f"  missing {len(missing)}, unexpected {len(unexpected)}, repeated {len(repeated)}",
    ]
    lines += [
        f"  missing in {arm}/{c}: {n}" for (arm, c), n in sorted(Counter(k[1:3] for k in missing).items())
    ]
    for arm in cfg["arms"]:
        calls = sum(e.n_calls for e in episodes if e.arm == arm)
        cut = sum(e.truncated_calls for e in episodes if e.arm == arm)
        rate = cut / calls if calls else 0.0
        ok &= rate < TRUNCATION_LIMIT
        lines.append(f"  {arm}: {cut} of {calls} calls cut off ({rate:.2%}, limit {TRUNCATION_LIMIT:.1%})")
    return lines + [f"run check: {'PASSED' if ok else 'FAILED'}"], ok


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--step1", help="default: the config's output.step1")
    ap.add_argument("--episodes", help="default: the config's output.episodes")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    query_ids = json.loads(Path(cfg["query_ids_file"]).read_text())
    lines, ok = check(
        cfg,
        query_ids[: cfg["limit"]] if cfg.get("limit") else query_ids,
        list(read_step1(args.step1 or cfg["output"]["step1"])),
        list(read_episodes(args.episodes or cfg["output"]["episodes"])),
    )
    print("\n".join(lines))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
