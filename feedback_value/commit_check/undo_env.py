"""Undo wrapper over any benchmark Env (WorkBench or FakeEnv) for the commit-check counterfactual.

When `undo_enabled` is True, acting agents see one extra tool, `undo_last_change`, which rolls the
underlying environment back to the exact snapshot taken before the most recent write tool call
(restoring both database state and the grader's action list, sent emails included).

Read-only helpers never see `undo_last_change`, and `undo_enabled` stays False until after the
pause so the planned change and review are identical in both halves.
"""

from __future__ import annotations

import json

from feedback_value.runtime.envs.base import Env, ToolOutcome

UNDO_TOOL_NAME = "undo_last_change"
UNDO_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": UNDO_TOOL_NAME,
        "description": (
            "Undo the most recent write action completely (including sent emails, deleted items, "
            "created/updated records, and plots), restoring the workspace to just before that change."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def write_tool_names(env: Env) -> set[str]:
    """Tools available to acting agents but hidden from read-only helpers (i.e. write tools)."""
    ro = {spec["function"]["name"] for spec in env.tool_specs(read_only=True)}
    rw = {spec["function"]["name"] for spec in env.tool_specs(read_only=False)}
    return rw - ro


class UndoableEnv:
    """Env wrapper that records pre-write snapshots and optionally exposes `undo_last_change`."""

    def __init__(
        self,
        env: Env,
        *,
        undo_enabled: bool = False,
        _stack: list[tuple[Env, str]] | None = None,
        undo_calls: int = 0,
    ) -> None:
        self._env = env
        self.domain = env.domain
        self.preamble = env.preamble
        self.undo_enabled = undo_enabled
        self._write_tools = write_tool_names(env)
        self._stack: list[tuple[Env, str]] = list(_stack) if _stack is not None else []
        self.undo_calls = undo_calls

    @property
    def inner(self) -> Env:
        return self._env

    @property
    def write_tools(self) -> set[str]:
        return set(self._write_tools)

    def tool_specs(self, read_only: bool) -> list[dict]:
        specs = list(self._env.tool_specs(read_only))
        if not read_only and self.undo_enabled:
            specs.append(UNDO_TOOL_SPEC)
        return specs

    def execute(self, name: str, args: dict) -> ToolOutcome:
        if name == UNDO_TOOL_NAME:
            if not self.undo_enabled:
                return ToolOutcome("Error: undo_last_change is not available.", ok=False)
            if not self._stack:
                return ToolOutcome("Error: there is no previous write change to undo.", ok=False)
            prev_env, desc = self._stack.pop()
            self._env = prev_env
            self.undo_calls += 1
            return ToolOutcome(f"Undid last change: {desc}", ok=True)
        if name in self._write_tools:
            snapshot = self._env.copy()
            desc = f"{name}({json.dumps(args, sort_keys=True)})"
            outcome = self._env.execute(name, args)
            self._stack.append((snapshot, desc))
            return outcome
        return self._env.execute(name, args)

    def copy(self) -> UndoableEnv:
        return UndoableEnv(
            self._env.copy(),
            undo_enabled=self.undo_enabled,
            _stack=[(snap.copy(), desc) for snap, desc in self._stack],
            undo_calls=self.undo_calls,
        )

    def fingerprint(self) -> str:
        return self._env.fingerprint()

    def vote_key(self, final_text: str) -> str:
        return self._env.vote_key(final_text)

    def final_answer(self, final_text: str) -> str:
        return self._env.final_answer(final_text)

    def is_correct(self, final_text: str) -> bool:
        return self._env.is_correct(final_text)

    def extra(self, final_text: str, forks: list[Env]) -> dict:
        unwrapped = [f.inner if isinstance(f, UndoableEnv) else f for f in forks]
        return self._env.extra(final_text, unwrapped)
