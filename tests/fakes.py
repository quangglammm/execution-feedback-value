"""A tiny fake world for offline tests: a key-value store with a read tool and a write tool.

The task is "write done=yes". The scripted model reads key "a", then writes done=yes, then says so,
whatever role it is playing, so every candidate can finish and be scored.
"""

from __future__ import annotations

import copy
import json
import math

from feedback_value.runtime.envs.base import Benchmark, Query, ToolOutcome
from feedback_value.runtime.llm import FakeLLM, FakeReply
from feedback_value.runtime.telemetry import P_TRUE_PROMPT

READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a key.",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    },
}
WRITE = {
    "type": "function",
    "function": {
        "name": "write",
        "description": "Write a key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
            "required": ["key", "value"],
        },
    },
}


class FakeEnv:
    domain = "workbench"
    preamble = ""

    def __init__(self, db: dict | None = None, writes: list | None = None) -> None:
        self.db = db if db is not None else {"a": "1"}
        self.writes = writes if writes is not None else []

    def tool_specs(self, read_only: bool) -> list[dict]:
        return [READ] if read_only else [READ, WRITE]

    def execute(self, name: str, args: dict) -> ToolOutcome:
        if name == "write":
            self.db[args["key"]] = args["value"]
            self.writes.append([args["key"], args["value"]])
            return ToolOutcome("ok")
        if args["key"] == "none":
            return ToolOutcome("[]", empty=True)
        if args["key"] not in self.db:
            return ToolOutcome("Error: key not found", ok=False)
        return ToolOutcome(self.db[args["key"]])

    def copy(self) -> FakeEnv:
        return FakeEnv(copy.deepcopy(self.db), list(self.writes))

    def fingerprint(self) -> str:
        return json.dumps(self.db, sort_keys=True)

    def vote_key(self, final_text: str) -> str:
        return json.dumps(sorted(self.writes))

    def final_answer(self, final_text: str) -> str:
        return final_text

    def is_correct(self, final_text: str) -> bool:
        return self.db.get("done") == "yes"

    def extra(self, final_text: str, forks: list) -> dict:
        return {"n_forks": len(forks)}


def fake_benchmark(n_queries: int = 2) -> Benchmark:
    queries = [Query(f"q{i}", f"Write done=yes (task {i}).", "yes") for i in range(n_queries)]
    return Benchmark("fake", queries, lambda q: FakeEnv())


def call(name: str, **args) -> FakeReply:
    return FakeReply(tool_calls=[(name, json.dumps(args))])


def script(messages: list[dict], tools: list[dict] | None, seed: int) -> str | FakeReply:
    """Helpers answer with text. Anyone who can act reads, then writes done=yes, then says so."""
    if messages[-1]["content"] == P_TRUE_PROMPT:  # the one-token P(True) call: "True", with its logprobs
        return FakeReply("True", token_logprobs=[["True", math.log(0.8), [["True", math.log(0.8)]]]])
    system = messages[0]["content"].lower()
    helper_text = {
        "planner": "1. read a. 2. write done=yes.",
        "verifier": "VERDICT: PASS\nNo problems.",
        "critic": "The plan is fine; finish it.",
        "manager": "SUBTASK: read a\nSUBTASK: check done",
        "specialist": "a is 1.",
        "debater": "I propose writing done=yes.",
    }
    for role, text in helper_text.items():
        if f"you are a {role}" in system:
            return text
    last = messages[-1]
    if last["role"] == "tool":
        return "All done." if last["content"] == "ok" else call("write", key="done", value="yes")
    has_written = any(m["role"] == "tool" and m["content"] == "ok" for m in messages)
    has_read = any(m["role"] == "tool" for m in messages)
    if has_written:  # asked to review or revise after finishing
        return "Revised: all done."
    return call("write", key="done", value="yes") if has_read else call("read", key="a")


def fake_llm() -> FakeLLM:
    return FakeLLM(script)
