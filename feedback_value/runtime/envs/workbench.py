"""WorkBench: a workplace simulator (email, calendar, CRM, analytics, project management).

We use the benchmark's own checkout for the tools and the grader (`data_path` points at
`<WorkBench>/data/processed/tasks_and_outcomes`; the checkout's `src` package is imported from
two directories up). An episode is correct iff the database it leaves behind matches the
expected outcome, i.e. scoring is by state, not by what the agent says.

Needs the `workbench` dependency group (pandas), and the WorkBench data, which is not in this repo.
"""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import importlib
import json
import pickle
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from feedback_value.runtime.envs.base import Benchmark, Env, Query, ToolOutcome

# Checked against every message string in WorkBench's tools (commit 49c7dfd): "Event not found.",
# "Status not valid. Please choose from: ...", "Missing task details.", "No search parameters provided."
ERROR_PATTERN = re.compile(
    r"not (found|provided|valid)|invalid|error|failed|missing"
    r"|must be one of|please provide|no search parameters",
    re.IGNORECASE,
)
MESSAGE_MAX_CHARS = 300  # the longest tool error is ~150 chars (it lists the valid choices)
EMPTY_PATTERN = re.compile(r"^\s*(\[\]|\{\}|none|no\b.*\b(found|match|results?)\b.*)\s*$", re.IGNORECASE)
FALLBACK_PREAMBLE = (
    "Today's date is Thursday, 2023-11-30 and the current time is 00:00:00. "
    "Remember the current date and time when completing tasks. "
    "Meetings must not start before 9am or end after 6pm."
)


def looks_like_error(text: str) -> bool:
    """WorkBench tools report failure as a short plain sentence. Data is JSON (starts with [ or {),
    so it is never an error, however many times it says "error"; long text is data too."""
    if text.lstrip().startswith(("[", "{")):
        return False
    return len(text) <= MESSAGE_MAX_CHARS and bool(ERROR_PATTERN.search(text))


def looks_empty(text: str) -> bool:
    return len(text) <= 120 and bool(EMPTY_PATTERN.match(text))


# ------------------------------------------------------------------ the WorkBench checkout

_checkout: SimpleNamespace | None = None


def import_checkout(data_path: Path) -> SimpleNamespace:
    """Import WorkBench's `src` package (once) and return the parts we use."""
    global _checkout
    data_path = Path(data_path).resolve()
    if data_path.name != "tasks_and_outcomes":
        raise ValueError(f"point data_path at <WorkBench>/data/processed/tasks_and_outcomes, got {data_path}")
    root = data_path.parents[2]
    if _checkout is not None:
        return _checkout
    sys.path.insert(0, str(root))
    state = importlib.import_module("src.tools.state")
    # WorkBench reads its CSVs relative to the working directory; make the paths absolute.
    state._CSV_PATHS = {k: str(root / v) for k, v in state._CSV_PATHS.items()}
    toolkits = importlib.import_module("src.tools.toolkits")
    _checkout = SimpleNamespace(
        state=state,
        tools={t.name: t for t in toolkits.all_tools},
        write_tools={t.name for t in toolkits.tools_with_side_effects},
        evaluation=importlib.import_module("src.evals.evaluation"),
        actions=importlib.import_module("src.evals.actions"),
        preamble=FALLBACK_PREAMBLE,
    )
    try:
        clock = importlib.import_module("src.data_generation.data_generation_utils").HARDCODED_CURRENT_TIME
        _checkout.preamble = (
            f"Today's date is {clock.strftime('%A')}, {clock.date()} and the current time is {clock.time()}. "
            "Remember the current date and time when completing tasks. "
            "Meetings must not start before 9am or end after 6pm."
        )
    except (ImportError, AttributeError):
        pass
    return _checkout


@contextmanager
def bound_state(wb: SimpleNamespace, state: Any) -> Iterator[None]:
    """WorkBench's tools read the database from a thread-local; point it at this episode's copy."""
    local = wb.state._local
    previous = getattr(local, "tool_state", None)
    local.tool_state = state
    try:
        yield
    finally:
        local.tool_state = previous


def action_tool(action: str) -> str:
    """The tool name of an action in the grader's format: 'email.send_email.func(...)' gives
    'email.send_email'."""
    return action.split(".func(", 1)[0]


def tool_spec(wb_tool: Any) -> dict:
    properties = {name: {"type": entry.get("type", "string")} for name, entry in wb_tool.args_schema.items()}
    required = [name for name, entry in wb_tool.args_schema.items() if "default" not in entry]
    parameters = {"type": "object", "properties": properties, "required": required}
    description = (wb_tool.description or "").strip()
    return {
        "type": "function",
        "function": {"name": wb_tool.name, "description": description, "parameters": parameters},
    }


# ------------------------------------------------------------------ the environment


class WorkBenchEnv:
    domain = "workbench"

    def __init__(self, wb: SimpleNamespace, query: Query, state: Any, actions: list[str] | None = None):
        self.wb = wb
        self.query = query
        self.state = state  # the databases; the only thing tools change
        self.actions: list[str] = actions or []  # every call made, in the grader's format
        self.preamble = wb.preamble

    def tool_specs(self, read_only: bool) -> list[dict]:
        names = [n for n in self.wb.tools if not (read_only and n in self.wb.write_tools)]
        return [tool_spec(self.wb.tools[n]) for n in names]

    def execute(self, name: str, args: dict) -> ToolOutcome:
        kwargs = {k: str(v) for k, v in args.items() if v is not None}  # WorkBench tools take strings
        with bound_state(self.wb, self.state):
            text = str(self.wb.tools[name].func(**kwargs))
        self.actions.append(self.wb.actions.convert_intermediate_step_to_function_call(name, kwargs))
        return ToolOutcome(text, ok=not looks_like_error(text), empty=looks_empty(text))

    def copy(self) -> WorkBenchEnv:
        return WorkBenchEnv(self.wb, self.query, copy.deepcopy(self.state), list(self.actions))

    def fingerprint(self) -> str:
        return hashlib.sha256(pickle.dumps(self.state)).hexdigest()

    def vote_key(self, final_text: str) -> str:
        """Self-consistency votes on what was DONE, not on what was said: the sorted write actions.

        Reads are left out: two members that make the same changes after different searches agree.
        (Not the database fingerprint: equal tables reached by different edits can pickle differently.)
        """
        return json.dumps(sorted(a for a in self.actions if action_tool(a) in self.wb.write_tools))

    def final_answer(self, final_text: str) -> str:
        return final_text.strip()[:500]

    def is_correct(self, final_text: str) -> bool:
        """Does the database now match the expected outcome? (WorkBench's own grader.)"""
        expected = ast.literal_eval(self.query.gold)
        with bound_state(self.wb, None):
            return bool(self.wb.evaluation.is_correct(list(self.actions), expected, ""))

    def extra(self, final_text: str, forks: list[Env]) -> dict:
        return {}


# ------------------------------------------------------------------ loading


def load(data_path: str | Path) -> Benchmark:
    """All `*_tasks_and_outcomes.csv` files in `data_path`; query ids are `workbench-<domain>-<row>`."""
    wb = import_checkout(Path(data_path))
    queries = []
    for csv_file in sorted(Path(data_path).glob("*_tasks_and_outcomes.csv")):
        domain = csv_file.name.removesuffix("_tasks_and_outcomes.csv")
        with csv_file.open(newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                # 690 tasks are 69 templates x 10 fillings, so tasks of one template succeed or fail together
                group = f"{domain}: {row['base_template']}"
                queries.append(Query(f"workbench-{domain}-{i}", row["task"], row["outcome"], group=group))

    def make_env(query: Query) -> WorkBenchEnv:
        return WorkBenchEnv(wb, query, wb.state._pristine_state().copy())

    return Benchmark("workbench", queries, make_env)
