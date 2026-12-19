"""What every benchmark must provide, so the agent and the continuations never care which one it is."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Query:
    id: str
    text: str
    gold: Any  # whatever the benchmark scores against (answer string, expected DB outcome, ...)
    meta: dict = field(default_factory=dict)
    group: str | None = None  # related queries share a group, see Step1Record.group


@dataclass
class ToolOutcome:
    """What one tool call returned. `ok=False` is a tool error; `empty` means it found nothing."""

    text: str
    ok: bool = True
    empty: bool = False


class Env(Protocol):
    """A live environment for ONE episode: tools plus the state those tools act on.

    Continuations branch from a snapshot, so `copy()` must give an independent environment:
    a write on the copy must never be visible on the original.
    """

    domain: str  # picks the solver prompt: "workbench" | "qa"
    preamble: str  # text every system prompt starts with (WorkBench's fixed clock), or ""

    def tool_specs(self, read_only: bool) -> list[dict]:
        """OpenAI-format tool specs. `read_only` hides the tools that change state."""
        ...

    def execute(self, name: str, args: dict) -> ToolOutcome: ...

    def copy(self) -> Env: ...

    def fingerprint(self) -> str:
        """Changes iff the environment state changed (used for the `state_changed` flag)."""
        ...

    def vote_key(self, final_text: str) -> str:
        """What self-consistency votes on: two runs 'agree' iff their keys are equal."""
        ...

    def final_answer(self, final_text: str) -> str: ...

    def is_correct(self, final_text: str) -> bool:
        """Outcome-based scoring of the finished episode."""
        ...

    def extra(self, final_text: str, forks: list[Env]) -> dict:
        """Benchmark-specific numbers for EpisodeRecord.extra. `forks` are all the environments
        the episode used (more than one only for self-consistency)."""
        ...


@dataclass
class Benchmark:
    name: str
    queries: list[Query]
    make_env: Callable[[Query], Env]  # a fresh environment in its initial state
