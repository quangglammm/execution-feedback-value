"""A tool-calling ReAct agent, and the step-1 / snapshot logic that H1 is built on.

The experiment in three moves:

1. `run_step1`  : the agent takes its first step (thought + one tool call + observation) on a fresh
                  environment. We get a Step1Record and the exact `State` s1 it left behind.
2. `State.copy` : every candidate continuation starts from its own deep copy of s1, so nothing one
                  continuation does (a DB write, a search) can leak into another.
3. `run_agent`  : the plain loop (model -> tool calls -> tool results -> model ...) that every
                  continuation uses to make progress from whatever state it was given.

Token rule: every model call goes through a `Ledger`, which is the only place tokens are summed.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

from feedback_value.records import Step1Record, Tokens
from feedback_value.runtime.envs.base import Env, Query, ToolOutcome
from feedback_value.runtime.faults import FAULT_MESSAGE
from feedback_value.runtime.llm import LLM, Reply, ToolCall
from feedback_value.runtime.prompts import system_prompt
from feedback_value.runtime.telemetry import count_hedges, entity_in_context, run_p_true, run_probe

TURN_CAP_MESSAGE = "You have used all your tool calls. Give your final answer now, without calling any tool."
STEP1_CALL_ID = "call_step1"  # fixed, so a rebuilt s1 is byte-identical to the original


class NonDeterministicEnvError(RuntimeError):
    """Replaying step 1's tool call on a fresh environment did not give the same observation."""


# ------------------------------------------------------------------ state and ledger


@dataclass
class State:
    """Everything a continuation needs to pick up where step 1 stopped: the chat so far + the world."""

    messages: list[dict]
    env: Env

    def copy(self) -> State:
        return State(copy.deepcopy(self.messages), self.env.copy())

    @property
    def finished(self) -> bool:
        """The last thing said was an assistant message with no tool call: the agent has answered."""
        last = self.messages[-1]
        return last["role"] == "assistant" and not last.get("tool_calls")

    @property
    def started(self) -> bool:
        """Has the agent said anything yet? False for a fresh start (the native arm)."""
        return any(m["role"] == "assistant" for m in self.messages)


@dataclass
class Ledger:
    """Sums tokens over every model call of an episode (or of step 1)."""

    tokens: Tokens = field(default_factory=Tokens)
    n_calls: int = 0
    truncated_calls: int = 0  # calls cut off by the max_tokens runaway guard
    call_output_tokens: list[int] = field(default_factory=list)  # one entry per call, to set the guard

    async def chat(
        self,
        llm: LLM,
        messages: list[dict],
        seed: int,
        tools: list[dict] | None,
        *,
        logprobs: bool = False,
        max_tokens: int | None = None,
    ) -> Reply:
        reply = await llm.chat(messages, seed=seed, tools=tools, logprobs=logprobs, max_tokens=max_tokens)
        self.tokens = self.tokens + reply.tokens
        self.n_calls += 1
        self.truncated_calls += reply.finish_reason == "length"
        self.call_output_tokens.append(reply.tokens.output)
        return reply


# ------------------------------------------------------------------ tools


def execute_tool_call(env: Env, call: ToolCall, *, read_only: bool, max_chars: int) -> ToolOutcome:
    """Run one tool call. A bad call is not a crash: the model sees the error and can retry."""
    allowed = {spec["function"]["name"] for spec in env.tool_specs(read_only)}
    if call.name not in allowed:
        return ToolOutcome(f"Error: unknown tool {call.name!r}. Available: {sorted(allowed)}", ok=False)
    try:
        args = json.loads(call.arguments) if call.arguments.strip() else {}
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except ValueError as e:
        return ToolOutcome(f"Error: malformed arguments: {e}", ok=False)
    try:
        outcome = env.execute(call.name, args)
    except Exception as e:
        return ToolOutcome(f"Error: {type(e).__name__}: {e}", ok=False)
    return ToolOutcome(outcome.text[:max_chars], outcome.ok, outcome.empty)


def tool_message(call_id: str, text: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


# ------------------------------------------------------------------ the agent loop


async def run_agent(
    llm: LLM,
    ledger: Ledger,
    messages: list[dict],
    env: Env,
    *,
    seed: int,
    max_turns: int,
    max_tool_chars: int,
    read_only: bool = False,
) -> str:
    """Continue the conversation in `messages` until the model answers without a tool call.

    `messages` and `env` are changed in place; returns the final text. The last allowed turn
    offers no tools and asks for a final answer, so every run ends with text.
    """
    specs = env.tool_specs(read_only)
    for turn in range(max_turns):
        last_turn = turn == max_turns - 1
        if last_turn:
            messages.append({"role": "user", "content": TURN_CAP_MESSAGE})
        reply = await ledger.chat(llm, messages, seed, None if last_turn else specs)
        messages.append(reply.message())
        if last_turn or not reply.tool_calls:
            return reply.text
        for call in reply.tool_calls:
            outcome = execute_tool_call(env, call, read_only=read_only, max_chars=max_tool_chars)
            messages.append(tool_message(call.id, outcome.text))
    raise AssertionError("unreachable: the last turn always returns")


# ------------------------------------------------------------------ step 1


def new_state(query: Query, env: Env) -> State:
    """A fresh start: the solver's system prompt and the question, nothing done yet."""
    system = system_prompt(env.domain, env.preamble, "Solver", read_only=False)
    return State(
        [{"role": "system", "content": system}, {"role": "user", "content": f"Problem:\n{query.text}"}], env
    )


def add_step1(messages: list[dict], thought: str, call: ToolCall | None, observation: str | None) -> None:
    """Append step 1 to the chat. Used by both `run_step1` and `rebuild_state`, so they agree."""
    if call is None:
        messages.append({"role": "assistant", "content": thought or None})
        return
    tool_call = {
        "id": STEP1_CALL_ID,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    }
    messages.append({"role": "assistant", "content": thought or None, "tool_calls": [tool_call]})
    messages.append(tool_message(STEP1_CALL_ID, observation or ""))


async def run_step1(
    query: Query,
    env: Env,
    llm: LLM,
    step1_seed: int,
    *,
    benchmark: str,
    max_tool_chars: int,
    inject_fault: bool = False,
    probe: bool = True,
) -> tuple[Step1Record, State]:
    """Run the shared first step and return its record and the state s1 to branch from.

    Step 1 is ONE model call. If it makes several tool calls we keep only the first, so that
    "the first tool call" and "its observation" are well defined. With `inject_fault` (the
    positive control) the call is not executed: the observation is a recoverable error.

    With `probe`, two extra side calls follow (see runtime/telemetry.py), never touching s1. The probe asks
    the model for its hop-1 entity and confidence on a copy of the step-1 chat; its tokens go on the record
    as `probe_tokens`. The P(True) call judges step 1's action without its observation; its tokens go on the
    record as `p_true_tokens`. Neither is in `tokens`.
    """
    state = new_state(query, env)
    before_step1 = list(state.messages)  # for P(True), which must not see what step 1 returned
    ledger = Ledger()
    specs = env.tool_specs(read_only=False)
    # Only this call and the P(True) call ask for logprobs (H3's uncertainty features); no other call does.
    reply = await ledger.chat(llm, state.messages, step1_seed, specs, logprobs=True)
    call = reply.tool_calls[0] if reply.tool_calls else None

    fingerprint_before = env.fingerprint()
    outcome: ToolOutcome | None = None
    if call is not None and inject_fault:
        outcome = ToolOutcome(FAULT_MESSAGE, ok=False)
    elif call is not None:
        outcome = execute_tool_call(env, call, read_only=False, max_chars=max_tool_chars)
    add_step1(state.messages, reply.text, call, outcome.text if outcome else None)

    flags = {
        "tool_error": outcome is not None and not outcome.ok,
        "state_changed": env.fingerprint() != fingerprint_before,
        "empty_result": outcome is not None and outcome.empty,
    }
    hedge_count, hedge_rate = count_hedges(reply.text)
    probe_ledger = Ledger()
    probed = await run_probe(llm, probe_ledger, state.messages, step1_seed) if probe else None
    entity = probed.entity if probed else None
    p_true_ledger = Ledger()
    judged = (
        await run_p_true(llm, p_true_ledger, before_step1, step1_seed, reply.text, call) if probe else None
    )
    record = Step1Record(
        benchmark=benchmark,
        query_id=query.id,
        query=query.text,
        step1_seed=step1_seed,
        thought=reply.text,
        tool_name=call.name if call else None,
        tool_args=call.arguments if call else None,
        observation=outcome.text if outcome else None,
        flags=flags,
        tokens=ledger.tokens,
        fault_injected=inject_fault and call is not None,
        logprob_mean=reply.logprob_mean,
        entropy_mean=reply.entropy_mean,
        token_logprobs=reply.token_logprobs,
        p_true=judged.p_true if judged else None,
        p_true_tokens=judged.tokens if judged else None,
        verbalized_confidence=probed.confidence if probed else None,
        hedge_count=hedge_count,
        hedge_rate=hedge_rate,
        hop1_entity=entity,
        entity_in_context=entity_in_context(entity, outcome.text if outcome else None),
        probe_tokens=probed.tokens if probed else None,
        truncated=reply.finish_reason == "length",
        probe_truncated=bool(probe_ledger.truncated_calls),
        group=query.group,
    )
    return record, state


def rebuild_state(query: Query, env: Env, record: Step1Record, *, max_tool_chars: int) -> State:
    """Recreate s1 from its saved record, so a resumed run does not have to redo step 1.

    We replay the one tool call on a fresh environment and insist on seeing the same
    observation. The environments are deterministic, so a mismatch means something changed
    since step 1 ran (data, code, cache) and branching from this s1 would be unsound.
    """
    state = new_state(query, env)
    if record.tool_name is None:
        add_step1(state.messages, record.thought, None, None)
        return state
    call = ToolCall(STEP1_CALL_ID, record.tool_name, record.tool_args or "")
    if not record.fault_injected:
        replayed = execute_tool_call(env, call, read_only=False, max_chars=max_tool_chars)
        if replayed.text != record.observation:
            raise NonDeterministicEnvError(
                f"replaying {record.tool_name}({record.tool_args}) changed the observation"
            )
    add_step1(state.messages, record.thought, call, record.observation)
    return state
