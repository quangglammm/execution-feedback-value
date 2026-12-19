"""MuSiQue with a CLOSED POOL retriever.

The search tool only searches the question's own paragraph pool (the supporting ones plus
MuSiQue's distractors; 20 paragraphs for all but 16 dev questions), with a hand-written BM25.
There is no model and no randomness in retrieval, so any difference between two arms comes from
the agents, not from the retriever:

  * the index is built once per question and never changes; `index_hash` fingerprints all of it
    (pools, tokenizer, parameters) so the hash can go in the pre-registration;
  * top-k is fixed and ties are broken by paragraph id;
  * every (question, normalized query) -> paragraph ids answer is written to a JSONL cache and
    replayed, so two arms (or a resumed run) issuing the same search see identical paragraphs;
  * the retrieved paragraph text is part of the observation, so it counts as input tokens.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from feedback_value.runtime.envs.base import Benchmark, Env, Query, ToolOutcome

K1, B = 1.5, 0.75
TOP_K = 3
TOKEN_PATTERN = r"[a-z0-9]+"
NO_MATCH = "No passage matches this query. Try other words."

SEARCH_SPEC = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the passages available for this question. Returns the best-matching passages.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Keywords or a short question."}},
            "required": ["query"],
        },
    },
}


# ------------------------------------------------------------------ BM25


def tokenize(text: str) -> list[str]:
    """Lowercase, keep runs of letters and digits."""
    return re.findall(TOKEN_PATTERN, text.lower())


@dataclass(frozen=True)
class Paragraph:
    id: int
    title: str
    text: str


class BM25Index:
    """BM25 over one question's paragraphs (title + text). Built once, never modified."""

    def __init__(self, paragraphs: list[Paragraph], k1: float = K1, b: float = B) -> None:
        self.paragraphs = sorted(paragraphs, key=lambda p: p.id)
        self.k1, self.b = k1, b
        docs = [tokenize(f"{p.title} {p.text}") for p in self.paragraphs]
        self.term_counts = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_length = sum(self.lengths) / len(docs)
        n = len(docs)
        doc_freq = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def score(self, query_terms: list[str], doc: int) -> float:
        counts, length = self.term_counts[doc], self.lengths[doc]
        norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
        return sum(
            self.idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm) for t in query_terms if t in counts
        )

    def search(self, query: str, k: int = TOP_K) -> list[int]:
        """Ids of the top-k paragraphs with a positive score. Ties are broken by lower id."""
        terms = tokenize(query)
        scored = [(self.score(terms, i), p.id) for i, p in enumerate(self.paragraphs)]
        scored = [(s, pid) for s, pid in scored if s > 0]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [pid for _, pid in scored[:k]]


def index_hash(pools: dict[str, list[Paragraph]], k: int = TOP_K) -> str:
    """sha256 over everything that determines retrieval: all pools, the tokenizer, BM25 params, top-k."""
    spec = {
        "tokenizer": f"lowercase; re.findall({TOKEN_PATTERN!r}); indexed text = title + ' ' + text",
        "bm25": {"k1": K1, "b": B, "idf": "log(1 + (N - df + 0.5) / (df + 0.5))"},
        "top_k": k,
        "tie_break": "paragraph id ascending",
        "pools": {
            qid: [[p.id, p.title, p.text] for p in sorted(ps, key=lambda p: p.id)]
            for qid, ps in sorted(pools.items())
        },
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ the replay cache


class RetrievalCache:
    """(question id, normalized query) -> paragraph ids, appended to a JSONL file and replayed."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.results: dict[tuple[str, str], list[int]] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.results[(row["question_id"], row["query"])] = row["paragraph_ids"]

    @staticmethod
    def normalize(query: str) -> str:
        """Queries that tokenize the same are the same search."""
        return " ".join(tokenize(query))

    def search(self, question_id: str, query: str, index: BM25Index) -> list[int]:
        key = (question_id, self.normalize(query))
        if key not in self.results:
            self.results[key] = index.search(query)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                row = {"question_id": key[0], "query": key[1], "paragraph_ids": self.results[key]}
                with self.path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
        return self.results[key]


# ------------------------------------------------------------------ scoring


def normalize_answer(s: str) -> str:
    """SQuAD normalization: lowercase, drop punctuation and articles, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, golds: list[str]) -> bool:
    return normalize_answer(prediction) in {normalize_answer(g) for g in golds}


def contains_gold(prediction: str, golds: list[str]) -> bool:
    """Looser than exact match: a gold answer appears in the prediction as whole words.

    Reported beside exact match, never instead of it: the gap shows how many answers were right
    but worded with something extra.
    """
    padded = f" {normalize_answer(prediction)} "
    return any(f" {normalize_answer(g)} " in padded for g in golds)


def extract_answer(text: str) -> str:
    """The text after the last 'The answer is'; if the model did not use it, the last line.

    Empty ones are skipped: a reply cut off right after "The answer is " keeps the answer it gave before.
    """
    found = re.findall(r"the answer is[:\s]*([^\n]+)", text, re.IGNORECASE)
    if found:
        answers = [a.strip().rstrip(".") for a in found]
        return next((a for a in reversed(answers) if a), "")
    lines = text.strip().splitlines()
    return lines[-1].strip() if lines else ""


# ------------------------------------------------------------------ the environment


class MusiqueEnv:
    """One episode's view of a question's closed pool. The only state is what has been retrieved."""

    domain = "qa"
    preamble = ""

    def __init__(
        self, query: Query, index: BM25Index, cache: RetrievalCache, retrieved: set[int] | None = None
    ):
        self.query = query
        self.index = index  # shared and frozen: copies point at the same one
        self.cache = cache
        self.retrieved: set[int] = retrieved or set()

    def tool_specs(self, read_only: bool) -> list[dict]:
        return [SEARCH_SPEC]  # searching changes nothing, so read-only agents get it too

    def execute(self, name: str, args: dict) -> ToolOutcome:
        query = str(args.get("query", "")).strip()
        if name != "search" or not query:
            return ToolOutcome("Error: call search with a non-empty query.", ok=False)
        ids = self.cache.search(self.query.id, query, self.index)
        if not ids:
            return ToolOutcome(NO_MATCH, empty=True)
        self.retrieved |= set(ids)
        by_id = {p.id: p for p in self.index.paragraphs}
        return ToolOutcome("\n\n".join(f"[{i}] {by_id[i].title}\n{by_id[i].text}" for i in ids))

    def copy(self) -> MusiqueEnv:
        return MusiqueEnv(self.query, self.index, self.cache, set(self.retrieved))

    def fingerprint(self) -> str:
        return ""  # searching never changes the world, so step 1 never "changes state"

    def vote_key(self, final_text: str) -> str:
        return normalize_answer(extract_answer(final_text))

    def final_answer(self, final_text: str) -> str:
        return extract_answer(final_text)

    def golds(self) -> list[str]:
        return [self.query.gold, *self.query.meta["aliases"]]

    def is_correct(self, final_text: str) -> bool:
        return exact_match(extract_answer(final_text), self.golds())

    def extra(self, final_text: str, forks: list[Env]) -> dict:
        """recall@k: the share of the question's supporting paragraphs the episode retrieved at any point.
        contains_gold: the looser score, as a check on exact match."""
        seen = set().union(*(f.retrieved for f in forks))  # type: ignore[attr-defined]
        supporting = set(self.query.meta["supporting"])
        return {
            "recall_at_k": len(seen & supporting) / len(supporting) if supporting else None,
            "contains_gold": contains_gold(extract_answer(final_text), self.golds()),
        }


# ------------------------------------------------------------------ loading


def load_pools(path: str | Path) -> tuple[list[Query], dict[str, list[Paragraph]]]:
    """Read a MuSiQue JSONL file. Unanswerable questions are dropped."""
    queries, pools, facts = [], {}, {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("answerable", True) is False:
            continue
        qid = str(row["id"])
        pools[qid] = [Paragraph(int(p["idx"]), p["title"], p["paragraph_text"]) for p in row["paragraphs"]]
        meta = {
            "aliases": list(row.get("answer_aliases") or []),
            "supporting": [int(p["idx"]) for p in row["paragraphs"] if p.get("is_supporting")],
        }
        queries.append(Query(qid, row["question"], str(row["answer"]), meta))
        facts[qid] = [hop["id"] for hop in row.get("question_decomposition") or []]
    groups = link_by_shared_facts(facts)
    for q in queries:
        q.group = groups[q.id]
    return queries, pools


def link_by_shared_facts(facts: dict[str, list]) -> dict[str, str]:
    """Group questions that are connected through shared single-hop facts: query id -> group name.

    MuSiQue builds its questions by composing single-hop ones and reuses them (one fact is in 48 dev
    questions), so connected questions are not independent evidence. The name is the group's first id.
    """
    group = {qid: qid for qid in facts}
    members = {qid: [qid] for qid in facts}
    first_with: dict = {}
    for qid, hops in facts.items():
        for hop in hops:
            other = group[first_with.setdefault(hop, qid)]
            mine = group[qid]
            if other != mine:  # merge the two groups
                for m in members[mine]:
                    group[m] = other
                members[other] += members.pop(mine)
    return {m: min(ids) for ids in members.values() for m in ids}


def load(queries: list[Query], pools: dict[str, list[Paragraph]], cache_path: str | Path) -> Benchmark:
    """Build the benchmark for the chosen queries. Each question's index is built once, here."""
    cache = RetrievalCache(cache_path)
    indexes = {q.id: BM25Index(pools[q.id]) for q in queries}
    return Benchmark("musique", queries, lambda q: MusiqueEnv(q, indexes[q.id], cache))
