"""Check the MuSiQue file and measure what the closed-pool retriever can do, with no model in the loop.

    uv run python scripts/musique_check.py [--path data/musique/musique_ans_v1.0_dev.jsonl]

1. Schema: 2,417 answerable questions, the official fields, up to 20 paragraphs each
   (the official dev file has 16 questions with 17-19 paragraphs; the pool is whatever the file gives).
2. BM25 recall@3 of the supporting paragraphs when searching with (a) the full question, and (b) the
   gold first-hop sub-question from `question_decomposition`. (b) is roughly what a good agent's
   first search looks like, so (a) vs (b) says how much of step 1's quality is in the query it writes.
3. The index hash is the same across two independent loads.
4. The retrieval cache replays identical results from disk, without the index.

Prints PASS/FAIL lines and writes the numbers to results/musique_check.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from feedback_value.runtime.envs import musique
from feedback_value.runtime.envs.musique import BM25Index, RetrievalCache

DEFAULT_PATH = "data/musique/musique_ans_v1.0_dev.jsonl"
N_QUESTIONS = 2417  # official musique_ans_v1.0_dev.jsonl
ROW_FIELDS = {
    "id",
    "paragraphs",
    "question",
    "question_decomposition",
    "answer",
    "answer_aliases",
    "answerable",
}
PARAGRAPH_FIELDS = {"idx", "title", "paragraph_text", "is_supporting"}
STEP_FIELDS = {"id", "question", "answer", "paragraph_support_idx"}


def read_rows(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def schema_problems(rows: list[dict], expected_n: int | None = N_QUESTIONS) -> list[str]:
    """Everything that differs from the official file's schema; an empty list means it matches."""
    problems = []
    if expected_n is not None and len(rows) != expected_n:
        problems.append(f"{len(rows)} rows, expected {expected_n}")
    if len({r.get("id") for r in rows}) != len(rows):
        problems.append("duplicate ids")
    for r in rows:
        if not ROW_FIELDS <= r.keys():
            problems.append(f"{r.get('id')}: missing {sorted(ROW_FIELDS - r.keys())}")
        elif not (
            r["answerable"] is True
            and 1 <= len(r["paragraphs"]) <= 20
            and all(PARAGRAPH_FIELDS <= p.keys() for p in r["paragraphs"])
            and any(p["is_supporting"] for p in r["paragraphs"])
            and all(STEP_FIELDS <= s.keys() for s in r["question_decomposition"])
            and 2 <= len(r["question_decomposition"]) <= 4
        ):
            problems.append(f"{r['id']}: malformed paragraphs, decomposition or answerable flag")
    return problems[:20]


# ------------------------------------------------------------------ recall


def top_k(query: str, index: BM25Index) -> set[int]:
    return set(index.search(query, musique.TOP_K))


def recall_at_k(rows: list[dict]) -> dict:
    """Mean share of supporting paragraphs in the top-3, and how often the first hop's own paragraph is."""
    sums: dict[str, dict[str, list[float]]] = {
        name: defaultdict(list) for name in ("full_question", "first_hop_subquestion")
    }
    for row in rows:
        pool = [musique.Paragraph(int(p["idx"]), p["title"], p["paragraph_text"]) for p in row["paragraphs"]]
        index = BM25Index(pool)
        supporting = {int(p["idx"]) for p in row["paragraphs"] if p["is_supporting"]}
        first_hop = row["question_decomposition"][0]
        queries = {"full_question": row["question"], "first_hop_subquestion": first_hop["question"]}
        for name, query in queries.items():
            found = top_k(query, index)
            hops = f"{len(row['question_decomposition'])}-hop"
            recall = len(found & supporting) / len(supporting)
            hit = float(int(first_hop["paragraph_support_idx"]) in found)
            for key in ("all", hops):
                sums[name][f"recall@3[{key}]"].append(recall)
                sums[name][f"hop1_paragraph_found@3[{key}]"].append(hit)
    return {
        name: {key: round(sum(v) / len(v), 4) for key, v in sorted(table.items())}
        | {"n_questions": len(table["recall@3[all]"])}
        for name, table in sums.items()
    }


# ------------------------------------------------------------------ determinism


def hash_is_stable(path: str | Path) -> tuple[bool, str]:
    """Load the file twice, independently, and compare the index hashes."""
    first = musique.index_hash(musique.load_pools(path)[1])
    second = musique.index_hash(musique.load_pools(path)[1])
    return first == second, first


class NoIndex:
    """Stands in for the index on replay: if the cache ever asks it to search, the replay is not a replay."""

    def search(self, query: str, k: int = musique.TOP_K) -> list[int]:
        raise AssertionError("cache miss on replay")


def cache_replays(rows: list[dict], n: int = 300) -> bool:
    """Search through a fresh cache, then reload it from disk: every answer must come back identical."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cache.jsonl"
        first, cache = {}, RetrievalCache(path)
        for row in rows[:n]:
            pool = [
                musique.Paragraph(int(p["idx"]), p["title"], p["paragraph_text"]) for p in row["paragraphs"]
            ]
            index = BM25Index(pool)
            for query in (row["question"], row["question_decomposition"][0]["question"]):
                first[(row["id"], query)] = cache.search(row["id"], query, index)
        replay = RetrievalCache(path)
        return all(replay.search(qid, q, NoIndex()) == ids for (qid, q), ids in first.items())  # type: ignore[arg-type]


# ------------------------------------------------------------------ main


def line(ok: bool, what: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {what}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", default=DEFAULT_PATH)
    parser.add_argument("--out", default="results/musique_check.json")
    args = parser.parse_args()
    if not Path(args.path).exists():
        print(f"{args.path} not found: run scripts/download_musique.py first", file=sys.stderr)
        return 2

    rows = read_rows(args.path)
    problems = schema_problems(rows)
    ok = line(not problems, f"schema matches the official file ({len(rows)} rows)")
    for p in problems:
        print("      ", p)
    stable, digest = hash_is_stable(args.path)
    ok &= line(stable, f"index hash identical across two loads ({digest[:16]}...)")
    ok &= line(cache_replays(rows), "retrieval cache replays identical results from disk")

    recall = recall_at_k(rows)
    for name, table in recall.items():
        print(
            f"{name:24} recall@3 = {table['recall@3[all]']:.3f}   hop-1 paragraph found = "
            f"{table['hop1_paragraph_found@3[all]']:.3f}   (n = {table['n_questions']})"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"index_hash": digest, "recall": recall}, indent=2))
    print(f"wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
