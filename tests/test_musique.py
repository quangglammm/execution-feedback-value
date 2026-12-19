"""The closed-pool retriever: BM25 known answers, caching, hashing, scoring, recall."""

from __future__ import annotations

import asyncio
import json

from feedback_value.runtime.agent import run_step1
from feedback_value.runtime.envs import musique
from feedback_value.runtime.envs.base import Query
from feedback_value.runtime.envs.musique import (
    BM25Index,
    Paragraph,
    RetrievalCache,
    contains_gold,
    exact_match,
    normalize_answer,
)
from feedback_value.runtime.llm import FakeLLM
from tests.fakes import call

POOL = [
    Paragraph(0, "Paris", "Paris is the capital of France."),
    Paragraph(1, "Berlin", "Berlin is the capital of Germany."),
    Paragraph(2, "Rome", "Rome is the capital of Italy and a very old city."),
    Paragraph(3, "Cats", "Cats are small animals."),
]


def test_questions_sharing_a_fact_end_up_in_one_group():
    facts = {"a": [1, 2], "b": [3, 4], "c": [2, 3], "d": [5], "e": []}  # c links a and b
    assert musique.link_by_shared_facts(facts) == {"a": "a", "b": "a", "c": "a", "d": "d", "e": "e"}


def test_bm25_ranks_the_matching_paragraph_first():
    index = BM25Index(POOL)
    assert index.search("capital of France")[0] == 0
    assert index.search("Germany capital")[0] == 1
    assert index.search("zebra") == []  # nothing matches -> nothing returned
    assert len(index.search("capital", k=2)) == 2


def test_bm25_score_matches_a_hand_computation():
    index = BM25Index([Paragraph(0, "x", "apple"), Paragraph(1, "y", "banana")])
    # N=2, df=1: idf = ln(1 + 1.5/1.5) = ln 2. Doc 0 = ["x","apple"], length 2 = average, so
    # norm = k1 and score = idf * tf * (k1+1) / (tf + k1) = ln2 * 2.5 / 2.5 = ln 2.
    assert abs(index.score(["apple"], 0) - 0.6931471805599453) < 1e-12
    assert index.score(["apple"], 1) == 0.0


def test_ties_are_broken_by_paragraph_id():
    twins = [
        Paragraph(7, "same", "alpha beta"),
        Paragraph(3, "same", "alpha beta"),
        Paragraph(5, "same", "alpha beta"),
    ]
    assert BM25Index(twins).search("alpha beta") == [3, 5, 7]
    assert BM25Index(list(reversed(twins))).search("alpha beta") == [3, 5, 7]  # input order is irrelevant


def test_cache_replays_identical_results_and_survives_a_restart(tmp_path):
    path = tmp_path / "cache.jsonl"
    index = BM25Index(POOL)
    first = RetrievalCache(path).search("q1", "Capital of FRANCE?", index)

    # another run: the cache answers, even from a different (here: empty-ish) index
    other_index = BM25Index([Paragraph(9, "z", "unrelated words")])
    replayed = RetrievalCache(path).search("q1", "capital of france", other_index)
    assert replayed == first
    assert len(path.read_text().splitlines()) == 1  # same normalized query: one line only
    assert json.loads(path.read_text())["query"] == "capital of france"


def test_index_hash_is_stable_and_sensitive():
    pools = {"q1": POOL, "q2": POOL[:2]}
    assert musique.index_hash(pools) == musique.index_hash(dict(reversed(list(pools.items()))))
    changed = {"q1": [*POOL[:3], Paragraph(3, "Cats", "Cats are big animals.")], "q2": POOL[:2]}
    assert musique.index_hash(changed) != musique.index_hash(pools)
    assert musique.index_hash(pools, k=4) != musique.index_hash(pools)


def test_exact_match_uses_squad_normalization():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert exact_match("An apple.", ["apple"])
    assert exact_match("Paris", ["London", "paris"])  # aliases count
    assert not exact_match("Paris, France", ["Paris"])
    assert musique.extract_answer("Thinking...\nThe answer is Paris.") == "Paris"


def test_a_reply_cut_off_mid_sentence_keeps_its_last_stated_answer():
    assert musique.extract_answer("The answer is 1943.\n\nThe answer is 1930.\n\nThe answer is ") == "1930"
    assert musique.extract_answer("The answer is ") == ""


def make_env(tmp_path):
    query = Query("q1", "What is the capital of France?", "Paris", {"aliases": [], "supporting": [0, 1]})
    return query, musique.MusiqueEnv(query, BM25Index(POOL), RetrievalCache(tmp_path / "c.jsonl"))


def test_recall_at_k_counts_supporting_paragraphs_seen_at_any_point(tmp_path):
    query, env = make_env(tmp_path)
    assert env.extra("", [env])["recall_at_k"] == 0.0
    env.execute("search", {"query": "capital of France"})
    assert env.extra("", [env])["recall_at_k"] in (0.5, 1.0)
    fork = env.copy()
    fork.execute("search", {"query": "Germany Berlin"})
    assert env.extra("", [env, fork])["recall_at_k"] == 1.0  # union over forks
    assert env.copy().retrieved == env.retrieved and env.copy().index is env.index


def test_contains_gold_accepts_extra_words_but_not_other_answers():
    assert contains_gold("the Treaty of Paris (1783)", ["Treaty of Paris"])
    assert contains_gold("at the Politburo", ["the Politburo", "Politburo"])
    assert not contains_gold("1930s", ["1930"])  # whole words only
    assert not contains_gold("the Louisiana Purchase", ["Treaty of Paris"])


def test_a_verbose_right_answer_is_wrong_but_logged_as_containing_the_gold(tmp_path):
    _, env = make_env(tmp_path)
    for answer, correct, contains in [
        ("Paris", True, True),
        ("in Paris", False, True),
        ("Rome", False, False),
    ]:
        text = f"The answer is {answer}."
        assert (env.is_correct(text), env.extra(text, [env])["contains_gold"]) == (correct, contains)


def test_search_observation_contains_paragraph_text_and_flags(tmp_path):
    query, env = make_env(tmp_path)
    llm = FakeLLM(lambda m, t, s: call("search", query="capital of France"))
    record, state = asyncio.run(run_step1(query, env, llm, 0, benchmark="musique", max_tool_chars=6000))
    assert "[0] Paris" in record.observation and "capital of France" in record.observation
    assert record.tokens.input > 0 and record.flags["empty_result"] is False

    llm = FakeLLM(lambda m, t, s: call("search", query="zebra"))
    record, _ = asyncio.run(run_step1(query, env.copy(), llm, 0, benchmark="musique", max_tool_chars=6000))
    assert record.flags["empty_result"] is True and record.flags["state_changed"] is False
