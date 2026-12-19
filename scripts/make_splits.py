"""Freeze which queries are for development, for the positive control and for evaluation.

    uv run --group workbench python scripts/make_splits.py

Writes configs/splits/<benchmark>_<split>.json (lists of query ids, in running order). The H1 and pilot
configs read these files, so no query can be in two splits. A file that exists is never overwritten: the
splits are part of the pre-registration.

  dev      prompts, smoke test and pilot. The same queries the pilot configs always pointed at (the first
           ones of the seed-7 shuffle), so the smoke test's 10 queries are inside it.
  control  WorkBench only: the 100 queries of the fault-injection positive control.
  eval     the confirmatory H1 queries. WorkBench has 690 tasks, so 60 dev + 100 control leave 530.

Splits are by query, not by group: a WorkBench template can have tasks in dev and in eval. What was
learned on dev is the prompts and the candidate list, which are the same for every template.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from feedback_value.h1.run import select_queries
from feedback_value.runtime.envs import musique, workbench
from feedback_value.runtime.envs.base import Query

SPLIT_DIR = Path("configs/splits")
DEV_SEED, EVAL_SEED = 7, 0


def make_splits(queries: list[Query], sizes: dict[str, int | None]) -> dict[str, list[str]]:
    """Split names and sizes in order, "dev" first; None means all that is left."""
    ids = [q.id for q in select_queries(queries, {"query_seed": DEV_SEED})]
    splits = {"dev": ids[: sizes["dev"]]}
    dev = set(splits["dev"])
    rest = [q.id for q in select_queries(queries, {"query_seed": EVAL_SEED}) if q.id not in dev]
    for name, size in sizes.items():
        if name != "dev":
            size = len(rest) if size is None else size
            splits[name], rest = rest[:size], rest[size:]
    return splits


def write(benchmark: str, splits: dict[str, list[str]]) -> None:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        path = SPLIT_DIR / f"{benchmark}_{name}.json"
        if path.exists():
            same = json.loads(path.read_text()) == ids
            print(f"{path}: kept ({'unchanged' if same else 'DIFFERS from what this script would write'})")
        else:
            path.write_text(json.dumps(ids, indent=0) + "\n")
            print(f"{path}: {len(ids)} queries")


def main() -> None:
    data_path = {
        b: Path(yaml.safe_load(Path(f"configs/h1_{b}.yaml").read_text())["data_path"])
        for b in ("workbench", "musique")
    }
    write(
        "workbench",
        make_splits(
            workbench.load(data_path["workbench"]).queries, {"dev": 60, "control": 100, "eval": None}
        ),
    )
    questions, _ = musique.load_pools(data_path["musique"])
    write("musique", make_splits(questions, {"dev": 100, "eval": 850}))


if __name__ == "__main__":
    main()
