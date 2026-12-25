"""Records and JSONL I/O for the commit-check experiment (separate from frozen H1 records)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from feedback_value.records import Tokens

# 2: reviewer sees write-tool docs, undo note in the prompt. 3: those docs name JSON keys, no Python examples.
SCHEMA = 3
BRANCHES = ("A", "B", "C", "D")


@dataclass
class PauseRecord:
    """One agent trajectory held just before its first reply containing a write tool call."""

    benchmark: str
    query_id: str
    query: str
    group: str | None
    pause_seed: int
    reached_write: bool
    # Pre-pause assistant turns (reads only) so a resumed run can rebuild pre_pause_state deterministically:
    # each item is {"text": str, "calls": [{"id": str, "name": str, "arguments": str, "observation": str}]}
    pre_pause_turns: list[dict]
    held_text: str
    # Every tool call in the held reply (at least one is a write when reached_write=True):
    # each item is {"id": str, "name": str, "arguments": str}
    held_calls: list[dict]
    planned_write_tools: list[str]
    planned_write_ok: bool | None  # whether executing held_calls matches expected writes / gold
    planned_write_kind: str | None  # "delete_or_send" | "chart" | "create_or_update" | "other"
    tokens: Tokens
    n_calls: int = 0
    truncated_calls: int = 0
    call_output_tokens: list[int] = field(default_factory=list)
    schema: int = SCHEMA


@dataclass
class CommitEpisodeRecord:
    """One continuation branch (A, B, C with/without undo, or D without undo) from a PauseRecord."""

    benchmark: str
    query_id: str
    group: str | None
    pause_seed: int
    branch: str  # "A" | "B" | "C" | "D"
    undo: bool
    cont_seed: int
    correct: bool
    tokens: Tokens  # whole episode, pre-pause prefix + held reply included
    n_calls: int = 0
    truncated_calls: int = 0
    call_output_tokens: list[int] = field(default_factory=list)
    reused_a: bool = False  # True when B or C passed review and reused A's continuation
    review_failed: bool | None = None  # None for A and D; True/False for B and C
    undo_calls: int = 0  # how many times undo_last_change succeeded in this episode
    planned_write_ok: bool | None = None
    extra: dict = field(default_factory=dict)
    schema: int = SCHEMA


def _to_json(record: PauseRecord | CommitEpisodeRecord) -> str:
    d = asdict(record)
    d["tokens"] = record.tokens.to_dict()
    return json.dumps(d, sort_keys=True)


def append(path: str | Path, record: PauseRecord | CommitEpisodeRecord) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(_to_json(record) + "\n")


def _read(path: str | Path, cls):
    path = Path(path)
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                d["tokens"] = Tokens.from_dict(d["tokens"])
                yield cls(**d)


def read_pauses(path: str | Path) -> Iterator[PauseRecord]:
    yield from _read(path, PauseRecord)


def read_episodes(path: str | Path) -> Iterator[CommitEpisodeRecord]:
    yield from _read(path, CommitEpisodeRecord)
