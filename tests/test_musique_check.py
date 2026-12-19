"""scripts/musique_check.py on a tiny synthetic MuSiQue-shaped file with known recall."""

from __future__ import annotations

import json

from scripts import musique_check as mc


def make_row(qid: str, question: str, hops: list[tuple[str, str]], distractors: list[str]) -> dict:
    """`hops` = (sub-question, supporting paragraph text); 20 paragraphs in all, supporting ones first."""
    texts = [t for _, t in hops] + distractors
    assert len(texts) == 20
    return {
        "id": qid,
        "question": question,
        "answer": "x",
        "answer_aliases": [],
        "answerable": True,
        "paragraphs": [
            {"idx": i, "title": f"T{i}", "paragraph_text": t, "is_supporting": i < len(hops)}
            for i, t in enumerate(texts)
        ],
        "question_decomposition": [
            {"id": i, "question": q, "answer": "x", "paragraph_support_idx": i}
            for i, (q, _) in enumerate(hops)
        ],
    }


# Row A: the full question shares words only with hop 1's paragraph, so it finds 1 of 2 supporting
# paragraphs; the first-hop sub-question finds hop 1 as well. Both recalls are 1/2.
ROW_A = make_row(
    "a",
    "Where was the author of Zebra Book born?",
    [
        ("Who is the author of Zebra Book?", "Zebra Book was written by Ann Lee."),
        ("Where was Ann Lee born?", "She grew up in Oslo."),
    ],
    [f"filler number {i} about nothing in particular" for i in range(18)],
)
# Row B: the full question is dominated by a distractor-heavy phrase, but the sub-question is exact.
ROW_B = make_row(
    "b",
    "What is the capital city of the country where Quillon is located?",
    [
        ("Where is Quillon located?", "Quillon is a village in Freedonia."),
        ("What is the capital of Freedonia?", "Zork is the capital."),
    ],
    [
        f"the capital city of country {i} is a place where people live and is located far away"
        for i in range(18)
    ],
)


def test_schema_check_accepts_a_valid_file_and_flags_broken_ones():
    assert mc.schema_problems([ROW_A, ROW_B], expected_n=2) == []
    assert mc.schema_problems([ROW_A, ROW_B]) == ["2 rows, expected 2417"]
    broken = {k: v for k, v in ROW_A.items() if k != "question_decomposition"}
    assert any("missing" in p for p in mc.schema_problems([broken], expected_n=1))
    assert any("malformed" in p for p in mc.schema_problems([{**ROW_A, "answerable": False}], expected_n=1))


def test_recall_with_known_answers():
    table = mc.recall_at_k([ROW_A, ROW_B])
    sub = table["first_hop_subquestion"]
    assert sub["hop1_paragraph_found@3[all]"] == 1.0  # the exact sub-question finds hop 1 in both rows
    assert table["full_question"]["n_questions"] == 2
    # row A, full question: Zebra/Book/author match paragraph 0 only -> recall 1/2
    one = mc.recall_at_k([ROW_A])
    assert one["full_question"]["recall@3[all]"] == 0.5
    assert one["first_hop_subquestion"]["recall@3[all]"] == 0.5
    assert one["full_question"]["recall@3[2-hop]"] == 0.5


def test_hash_stability_and_cache_replay(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [ROW_A, ROW_B]) + "\n")
    stable, digest = mc.hash_is_stable(path)
    assert stable and len(digest) == 64
    assert mc.cache_replays(mc.read_rows(path))
