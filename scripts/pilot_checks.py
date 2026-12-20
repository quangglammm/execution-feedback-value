"""What each of the verifier's two checks did in the pilots, by replaying the saved transcripts.

    uv run --group workbench python scripts/pilot_checks.py results/pilot-1/pilot results/pilot-4b-1/pilot_4b

A folder may also hold the positive control (results/control-1/h1). Its queries with an injected error are
skipped.

The `verifier` candidate is reviewed twice: once after step 1, and once after the solver's attempt. The
records only hold the final score. Here we score the attempt as it stood just before check 2, so that

    effect of check 1 = (score before check 2) - (score of `alone`)
    effect of check 2 = (final score) - (score before check 2)

WorkBench is scored by executing the recorded tool calls again on a fresh database with the benchmark's own
grader; MuSiQue by matching the answer the solver had given. The script stops if any replayed final score
differs from the recorded one. Numbers from the two pilots are in docs/pilots.md.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from feedback_value.records import read_step1
from feedback_value.runtime.agent import execute_tool_call
from feedback_value.runtime.continuations import verdict_is_fail
from feedback_value.runtime.envs import musique, workbench
from feedback_value.runtime.llm import ToolCall

WORKBENCH = "data/workbench/data/processed/tasks_and_outcomes"
MUSIQUE = "data/musique/musique_ans_v1.0_dev.jsonl"
SECOND_REVIEW = "A verifier found problems"  # how the solver is told about a failed second review


def solver_parts(transcript: dict) -> tuple[list[dict], list[dict]]:
    """The solver's messages before and after it was told that the second review failed."""
    chat = next(c["messages"] for c in transcript["chats"] if c["agent"] == "Solver")[2:]
    for i, message in enumerate(chat):
        if message["role"] == "user" and message["content"].startswith(SECOND_REVIEW):
            return chat[:i], chat[i:]
    return chat, []


def second_review_failed(transcript: dict) -> bool:
    reviews = [c["messages"][-1]["content"] or "" for c in transcript["chats"] if c["agent"] == "Verifier"]
    return len(reviews) > 1 and verdict_is_fail(reviews[1])


# ------------------------------------------------------------------ scoring an attempt, per benchmark


def run_calls(env, messages: list[dict]) -> None:
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call["function"]
            execute_tool_call(
                env,
                ToolCall("replay", function["name"], function["arguments"]),
                read_only=False,
                max_chars=2000,
            )


def worst_mistake(env) -> str:
    """Why a wrong WorkBench attempt is wrong, by the kind of change that would have to be taken back."""
    expected = {a.lower() for a in ast.literal_eval(env.query.gold)}
    writes = [a for a in env.actions if workbench.action_tool(a) in env.wb.write_tools]
    tools = [workbench.action_tool(a) for a in writes if a.lower() not in expected]
    if any(re.search("delete|send|forward|reply", tool) for tool in tools):
        return "wrong delete or send (cannot be undone)"
    if any("create_plot" in tool for tool in tools):
        return "wrong chart (no tool to delete it)"
    return "wrong create or update (could be undone)" if tools else "only a missing action"


def score_workbench(transcript: dict, queries: dict, make_env) -> tuple[bool, bool, str]:
    env = make_env(queries[transcript["query_id"]])
    first, rest = solver_parts(transcript)
    run_calls(env, first)
    before, mistake = env.is_correct(""), worst_mistake(env)
    run_calls(env, rest)
    return before, env.is_correct(""), mistake


def score_musique(transcript: dict, queries: dict, _make_env) -> tuple[bool, bool, str]:
    query = queries[transcript["query_id"]]

    def right(messages: list[dict]) -> bool:
        said = [m["content"] or "" for m in messages if m["role"] == "assistant" and not m.get("tool_calls")]
        golds = [query.gold, *query.meta["aliases"]]
        return musique.exact_match(musique.extract_answer(said[-1] if said else ""), golds)

    first, rest = solver_parts(transcript)
    return right(first), right(first + rest), "wrong answer"


# ------------------------------------------------------------------ report


def effect(after: dict, before: dict) -> str:
    """Mean change over queries (seeds averaged first) with its standard error, in points."""
    diff = np.array([np.mean(after[q]) - np.mean(before[q]) for q in sorted(after)]) * 100
    return f"{diff.mean():+5.1f} +- {diff.std(ddof=1) / len(diff) ** 0.5:.1f}"


def report(path: Path, benchmark: str, score, queries: dict, make_env) -> None:
    alone, before, final = {}, {}, {}
    counts, mistakes = Counter(), {}
    injected = {
        r.query_id for f in path.glob(f"{benchmark}*.step1.jsonl") for r in read_step1(f) if r.fault_injected
    }
    lines = [t for f in path.glob(f"{benchmark}*.transcripts.jsonl") for t in f.read_text().splitlines()]
    if not lines:
        return
    for line in lines:
        transcript = json.loads(line)
        if transcript["candidate"] not in ("alone", "verifier") or transcript["query_id"] in injected:
            continue
        was_right, is_right, mistake = score(transcript, queries, make_env)
        if is_right != transcript["correct"]:
            raise SystemExit(f"replay differs from the record: {transcript['query_id']}")
        query = transcript["query_id"]
        if transcript["candidate"] == "alone":
            alone.setdefault(query, []).append(is_right)
            continue
        before.setdefault(query, []).append(was_right)
        final.setdefault(query, []).append(is_right)
        counts[was_right, second_review_failed(transcript), is_right] += 1
        if not was_right:
            mistakes.setdefault(mistake, []).append(is_right)

    print(f"\n{path} / {benchmark}: every replayed score matches its record")
    print(f"  check 1 {effect(before, alone)} points, check 2 {effect(final, before)} points")
    for was_right, name, outcome in ((True, "right", "broken"), (False, "wrong", "fixed")):
        runs = sum(n for (right, _, _), n in counts.items() if right == was_right)
        rejected = sum(n for (right, failed, _), n in counts.items() if right == was_right and failed)
        changed = counts[was_right, True, not was_right]
        print(f"  {name} before check 2: {runs}, rejected {rejected}, then {outcome} {changed}")
    for mistake, ended_right in sorted(mistakes.items()):
        print(f"    {mistake}: {sum(ended_right)} of {len(ended_right)} ended right")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pilots", nargs="+", type=Path, help="folders holding <benchmark>.transcripts.jsonl")
    pilots = parser.parse_args().pilots
    bench = workbench.load(WORKBENCH)
    questions, _ = musique.load_pools(MUSIQUE)
    for path in pilots:
        report(path, "workbench", score_workbench, {q.id: q for q in bench.queries}, bench.make_env)
        report(path, "musique", score_musique, {q.id: q for q in questions}, None)


if __name__ == "__main__":
    main()
