"""What one experiment run writes down.

This file is the contract between the code that *runs* agents (feedback_value/runtime)
and the code that *analyses* the runs (feedback_value/analysis). Both sides only
talk through these two record types, stored as append-only JSONL files.

    Step1Record   one per (query, step-1 seed): the shared first step z1 that
                  every branched continuation starts from.
    EpisodeRecord one per finished episode: a candidate continuation that was
                  either branched from a Step1Record or run from scratch.

Token rule (Paper A, "one budget"): an episode's cost is its *total* tokens,
thinking included and cached prompt tokens counted in full. For a branched
episode that total includes the shared step-1 tokens, so branched and native
episodes are measured the same way.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

# 2: soft step-1 telemetry on Step1Record. 3: `group` on Step1Record.
# 4: the step-1 call's token logprobs and the P(True) call on Step1Record.
# Older lines still read; the fields they lack default to None.
SCHEMA = 4

CANDIDATES = (
    "alone",
    "sc",
    "planner_executor",
    "verifier",
    "critic",
    "two_level",
    "debate",
    "random_dag",
)
ARMS = ("branch", "native")
# Step1Record fields holding the cost of calls made beside step 1; they are in no episode's tokens.
SIDE_CALL_TOKENS = ("probe_tokens", "p_true_tokens")


@dataclass
class Tokens:
    """Token counts for one call, step or episode.

    `input` includes `cached` (cached tokens are a subset of input, counted in full).
    `output` includes `thinking` (thinking tokens are a subset of output).
    So the total is simply input + output.
    """

    input: int = 0
    cached: int = 0
    output: int = 0
    thinking: int = 0

    @property
    def total(self) -> int:
        return self.input + self.output

    def __add__(self, other: Tokens) -> Tokens:
        return Tokens(
            self.input + other.input,
            self.cached + other.cached,
            self.output + other.output,
            self.thinking + other.thinking,
        )

    def to_dict(self) -> dict:
        return {**asdict(self), "total": self.total}

    @classmethod
    def from_dict(cls, d: dict) -> Tokens:
        return cls(d["input"], d.get("cached", 0), d["output"], d.get("thinking", 0))


@dataclass
class Step1Record:
    benchmark: str  # "workbench" | "musique" | ...
    query_id: str
    query: str
    step1_seed: int
    thought: str  # the agent's text before (or instead of) its first tool call
    tool_name: str | None  # None if the agent answered without calling a tool
    tool_args: str | None  # JSON string, as the model produced it
    observation: str | None  # what the environment returned
    flags: dict[str, bool]  # tool_error, state_changed, empty_result
    tokens: Tokens
    fault_injected: bool = False  # positive control: observation replaced by a recoverable error
    # Single-pass uncertainty over the generated tokens of the step-1 call (used by H3).
    logprob_mean: float | None = None
    entropy_mean: float | None = None
    # The same call token by token (schema 4), so that other uncertainty estimators can be computed after the
    # runs: [token, logprob, [[alternative, logprob], ...]] per generated token. None = no logprobs served.
    token_logprobs: list[list] | None = None
    # P(True) (schema 4): probability the model gives to its own step-1 action being right, judged BEFORE it
    # sees the observation, so nothing from the environment leaks in. p("True") / (p("True") + p("False")).
    p_true: float | None = None
    # Cost of the P(True) call, kept apart like `probe_tokens` below: a policy that uses p_true is charged it.
    p_true_tokens: Tokens | None = None
    # Soft telemetry (H3), schema 2; all causal (step 1 only). See runtime/telemetry.py.
    verbalized_confidence: float | None = None  # 0-1, from the probe
    hedge_count: int | None = None  # hedge expressions in `thought`
    hedge_rate: float | None = None  # hedges per word of `thought`
    hop1_entity: str | None = None  # entity the agent says step 1 found, from the probe
    entity_in_context: bool | None = None  # hop1_entity appears in `observation`
    # Cost of the probe call. NOT in `tokens` or in any episode's tokens: a policy that uses
    # probe-derived features (verbalized_confidence, hop1_entity, entity_in_context) must be
    # charged this when budgets are matched. None = no probe was run.
    probe_tokens: Tokens | None = None
    truncated: bool = False  # the step-1 call hit the max_tokens runaway guard
    probe_truncated: bool = False
    # Queries that are not independent of each other share a group (WorkBench: the task template; MuSiQue:
    # questions linked by a shared single-hop fact). The bootstrap resamples groups. None = its own group.
    group: str | None = None
    schema: int = SCHEMA


@dataclass
class EpisodeRecord:
    benchmark: str
    query_id: str
    arm: str  # "branch" (from the shared step-1 state) or "native" (from scratch)
    candidate: str  # one of CANDIDATES
    seed: int  # continuation seed (R seeds per candidate)
    step1_seed: int | None  # which Step1Record it branched from; None for native
    correct: bool
    tokens: Tokens  # whole episode, step 1 included
    n_calls: int = 0
    truncated_calls: int = 0  # calls that hit the max_tokens runaway guard (step 1 included)
    call_output_tokens: list[int] = field(default_factory=list)  # per call, step 1 first; sets the guard
    fault_injected: bool = False
    answer: str | None = None
    extra: dict = field(default_factory=dict)  # e.g. {"recall_at_k": 0.5} on MuSiQue
    schema: int = SCHEMA


# ---------------------------------------------------------------- JSONL I/O


def _to_json(record: Step1Record | EpisodeRecord) -> str:
    d = asdict(record)
    d["tokens"] = record.tokens.to_dict()
    for side_call in SIDE_CALL_TOKENS:
        if d.get(side_call) is not None:
            d[side_call] = getattr(record, side_call).to_dict()
    return json.dumps(d, sort_keys=True)


def append(path: str | Path, record: Step1Record | EpisodeRecord) -> None:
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
                for side_call in SIDE_CALL_TOKENS:
                    if d.get(side_call) is not None:
                        d[side_call] = Tokens.from_dict(d[side_call])
                yield cls(**d)


def read_step1(path: str | Path) -> Iterator[Step1Record]:
    yield from _read(path, Step1Record)


def read_episodes(path: str | Path) -> Iterator[EpisodeRecord]:
    yield from _read(path, EpisodeRecord)
