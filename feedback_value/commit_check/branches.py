"""Pause-and-hold loop and the four commit-check branches (A, B, C, D).

See docs/commit-check-spec.md for the design:
  Pause: run the single agent until its first reply containing a write tool call; hold that reply.
  A (alone): execute the planned change and carry on.
  B (check before): review the planned change before executing it. Pass -> reuse A; Fail -> do not
                    execute it, give the solver the review, and carry on.
  C (check after): execute the planned change, then review it and its result. Pass -> reuse A;
                   Fail -> give the solver the review and carry on.
  D (sc at pause): drop the planned change; run m=3 self-consistency members from pre-pause state.
"""

from __future__ import annotations

import ast
import asyncio
import re
from dataclasses import dataclass

from feedback_value.commit_check.records import CommitEpisodeRecord, PauseRecord
from feedback_value.commit_check.undo_env import UndoableEnv
from feedback_value.records import Tokens
from feedback_value.runtime.agent import (
    TURN_CAP_MESSAGE,
    Ledger,
    NonDeterministicEnvError,
    State,
    execute_tool_call,
    new_state,
    tool_message,
)
from feedback_value.runtime.continuations import (
    SEED_STRIDE,
    Params,
    Team,
    majority_index,
    problem,
    render_trajectory,
    verdict_is_fail,
)
from feedback_value.runtime.envs.base import Env, Query
from feedback_value.runtime.llm import LLM, Reply, ToolCall


@dataclass
class PauseBundle:
    record: PauseRecord
    pre_pause_state: State  # UndoableEnv(undo_enabled=False), messages up to right before held_reply
    held_reply: Reply | None  # None when reached_write=False


@dataclass
class ReviewResult:
    text: str
    failed: bool
    ledger: Ledger
    chats: list[dict]


def classify_write_kind(write_tools: list[str]) -> str:
    if any(re.search(r"delete|send|forward|reply", t) for t in write_tools):
        return "delete_or_send"
    if any("create_plot" in t for t in write_tools):
        return "chart"
    if any(re.search(r"create|update|add|edit|write", t) for t in write_tools):
        return "create_or_update"
    return "other"


def format_held_reply(held_reply: Reply, tool_results: list[str] | None = None) -> str:
    """Format the held reply identically for B (without results) and C (with results)."""
    lines: list[str] = []
    if held_reply.text.strip():
        lines.append(held_reply.text.strip())
    for idx, call in enumerate(held_reply.tool_calls):
        lines.append(f"Tool call: {call.name}({call.arguments})")
        if tool_results is not None:
            lines.append(f"Tool result: {tool_results[idx]}")
    return "\n".join(lines)


def apply_held_reply(
    pre_pause_state: State,
    held_reply: Reply,
    *,
    max_tool_chars: int,
    undo_enabled: bool = False,
) -> tuple[State, list[str]]:
    """Copy pre_pause_state, execute held_reply calls (snapshotting writes), and return state + outputs."""
    state = pre_pause_state.copy()
    assert isinstance(state.env, UndoableEnv)
    state.env.undo_enabled = undo_enabled
    state.messages.append(held_reply.message())
    results: list[str] = []
    for call in held_reply.tool_calls:
        outcome = execute_tool_call(state.env, call, read_only=False, max_chars=max_tool_chars)
        state.messages.append(tool_message(call.id, outcome.text))
        results.append(outcome.text)
    return state, results


def evaluate_planned_change(
    pre_pause_state: State,
    held_reply: Reply,
    *,
    max_tool_chars: int,
) -> tuple[bool | None, list[str], str]:
    """Judge whether the held write(s) are right on a scratch copy without touching pre_pause_state.

    For single-write tasks (and FakeEnv), `after.is_correct("")` settles it directly. For multi-write
    WorkBench tasks where `query.gold` is a list of expected action strings, executing only the first
    write cannot complete the whole task yet; it counts as right if every newly executed write matches
    an expected action in `query.gold`.
    """
    assert isinstance(pre_pause_state.env, UndoableEnv)
    write_tools = pre_pause_state.env.write_tools
    planned_writes = [c.name for c in held_reply.tool_calls if c.name in write_tools]
    kind = classify_write_kind(planned_writes)

    before_inner = pre_pause_state.env.inner
    before_n_actions = len(getattr(before_inner, "actions", []))
    after_state, _ = apply_held_reply(
        pre_pause_state, held_reply, max_tool_chars=max_tool_chars, undo_enabled=False
    )
    after_inner = after_state.env.inner
    if after_state.env.is_correct(""):
        return True, planned_writes, kind

    # WorkBench multi-action check: compare newly appended write actions against query.gold
    wb = getattr(after_inner, "wb", None)
    query = getattr(after_inner, "query", None)
    actions = getattr(after_inner, "actions", None)
    if wb is not None and query is not None and actions is not None:
        try:
            expected_list = ast.literal_eval(query.gold)
        except (ValueError, SyntaxError):
            return False, planned_writes, kind
        if isinstance(expected_list, list) and len(expected_list) > 1:
            expected_lower = {a.lower() for a in expected_list}
            new_writes = [
                a for a in actions[before_n_actions:] if a.split(".func(", 1)[0] in wb.write_tools
            ]
            ok = bool(new_writes) and all(a.lower() in expected_lower for a in new_writes)
            return ok, planned_writes, kind
    return False, planned_writes, kind


async def run_until_pause(
    query: Query,
    env: Env,
    llm: LLM,
    pause_seed: int,
    *,
    benchmark: str,
    params: Params,
) -> PauseBundle:
    """Run the single agent until its first reply containing a write tool call, and hold that reply."""
    undo_env = UndoableEnv(env, undo_enabled=False)
    state = new_state(query, undo_env)
    ledger = Ledger()
    specs = undo_env.tool_specs(read_only=False)
    pre_pause_turns: list[dict] = []

    for turn in range(params.max_turns):
        last_turn = turn == params.max_turns - 1
        if last_turn:
            state.messages.append({"role": "user", "content": TURN_CAP_MESSAGE})
        reply = await ledger.chat(llm, state.messages, pause_seed, None if last_turn else specs)
        if last_turn or not reply.tool_calls:
            record = PauseRecord(
                benchmark=benchmark,
                query_id=query.id,
                query=query.text,
                group=query.group,
                pause_seed=pause_seed,
                reached_write=False,
                pre_pause_turns=pre_pause_turns,
                held_text=reply.text,
                held_calls=[],
                planned_write_tools=[],
                planned_write_ok=None,
                planned_write_kind=None,
                tokens=ledger.tokens,
                n_calls=ledger.n_calls,
                truncated_calls=ledger.truncated_calls,
                call_output_tokens=list(ledger.call_output_tokens),
            )
            return PauseBundle(record, state, held_reply=None)

        if any(call.name in undo_env.write_tools for call in reply.tool_calls):
            planned_ok, planned_writes, kind = evaluate_planned_change(
                state, reply, max_tool_chars=params.max_tool_chars
            )
            record = PauseRecord(
                benchmark=benchmark,
                query_id=query.id,
                query=query.text,
                group=query.group,
                pause_seed=pause_seed,
                reached_write=True,
                pre_pause_turns=pre_pause_turns,
                held_text=reply.text,
                held_calls=[
                    {"id": c.id, "name": c.name, "arguments": c.arguments} for c in reply.tool_calls
                ],
                planned_write_tools=planned_writes,
                planned_write_ok=planned_ok,
                planned_write_kind=kind,
                tokens=ledger.tokens,
                n_calls=ledger.n_calls,
                truncated_calls=ledger.truncated_calls,
                call_output_tokens=list(ledger.call_output_tokens),
            )
            return PauseBundle(record, state, held_reply=reply)

        # Read-only turn: execute and keep going
        state.messages.append(reply.message())
        turn_calls = []
        for call in reply.tool_calls:
            outcome = execute_tool_call(
                state.env, call, read_only=False, max_chars=params.max_tool_chars
            )
            state.messages.append(tool_message(call.id, outcome.text))
            turn_calls.append(
                {
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.arguments,
                    "observation": outcome.text,
                }
            )
        pre_pause_turns.append({"text": reply.text, "calls": turn_calls})

    raise AssertionError("unreachable: last_turn always returns")


def rebuild_pause(query: Query, env: Env, record: PauseRecord, *, max_tool_chars: int) -> PauseBundle:
    """Deterministically recreate pre_pause_state from a saved PauseRecord on resume."""
    undo_env = UndoableEnv(env, undo_enabled=False)
    state = new_state(query, undo_env)
    for turn in record.pre_pause_turns:
        calls = [ToolCall(c["id"], c["name"], c["arguments"]) for c in turn["calls"]]
        reply = Reply(text=turn["text"], tool_calls=calls, tokens=Tokens())
        state.messages.append(reply.message())
        for c_dict, call in zip(turn["calls"], calls, strict=True):
            replayed = execute_tool_call(state.env, call, read_only=False, max_chars=max_tool_chars)
            if replayed.text != c_dict["observation"]:
                raise NonDeterministicEnvError(
                    f"replaying pre-pause {call.name}({call.arguments}) changed observation"
                )
            state.messages.append(tool_message(call.id, replayed.text))

    held_reply: Reply | None = None
    if record.reached_write:
        held_calls = [ToolCall(c["id"], c["name"], c["arguments"]) for c in record.held_calls]
        held_reply = Reply(text=record.held_text, tool_calls=held_calls, tokens=Tokens())
    return PauseBundle(record, state, held_reply)


# ------------------------------------------------------------------ the four branches


def _strip_python_examples(desc: str) -> str:
    """Drop NumPy-style Examples sections whose positional `>>>` calls mislead JSON tool review."""
    m = re.search(r"\n\s*Examples\s*\n\s*-+\s*\n", desc)
    return desc[: m.start()].rstrip() if m else desc.strip()


def format_write_tool_docs(env: Env, held_reply: Reply) -> str:
    """Format JSON-key parameter docs for hidden write tool(s) called in `held_reply`.

    Read-only verifiers do not receive write tools in their callable `tools` list, so without these
    reference docs they hallucinate that valid write tools or enum parameters do not exist. Avoid
    Python positional signatures and `>>>` examples, which conflict with JSON-rendered tool calls.
    """
    ro_names = {s["function"]["name"] for s in env.tool_specs(read_only=True)}
    all_specs = {s["function"]["name"]: s["function"] for s in env.tool_specs(read_only=False)}
    seen: list[str] = []
    for call in held_reply.tool_calls:
        if call.name not in ro_names and call.name in all_specs and call.name not in seen:
            seen.append(call.name)
    if not seen:
        return ""

    blocks: list[str] = []
    for name in seen:
        fn = all_specs[name]
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        required = set(params.get("required") or [])
        keys = ", ".join(f'"{k}"' + (" (required)" if k in required else "") for k in props)
        desc = _strip_python_examples(fn.get("description") or "")
        head = f"Tool: {name}\nJSON argument keys: {{{keys}}}"
        blocks.append(f"{head}\n{desc}" if desc else head)
    header = (
        "Reference documentation for the write tool(s) called below "
        "(the acting agent has all write tools listed in your system instructions; "
        "they are omitted from your callable tool list only because you are read-only; "
        "tool calls below are shown as `tool_name({json_arguments})`, which is the normal JSON "
        "tool-call format, not a single dictionary argument):"
    )
    return header + "\n\n" + "\n\n".join(blocks)


def _review_prompt(pre_pause_state: State, held_reply: Reply, tool_results: list[str] | None) -> str:
    """Identical wording for B (before) and C (after) except for the one required sentence."""
    prior = render_trajectory(pre_pause_state.messages)
    sections = []
    if prior:
        sections.append("Progress so far:\n" + prior)
    docs = format_write_tool_docs(pre_pause_state.env, held_reply)
    if docs:
        sections.append(docs)
    if tool_results is None:
        header = "Action to review (this change has not been made yet):"
    else:
        header = "Action to review (this change has been made):"
    sections.append(f"{header}\n{format_held_reply(held_reply, tool_results)}")
    return problem(pre_pause_state, *sections)


async def run_review(
    pre_pause_state: State,
    review_env: Env,
    held_reply: Reply,
    tool_results: list[str] | None,
    llm: LLM,
    cont_seed: int,
    params: Params,
) -> ReviewResult:
    """Run one read-only Verifier review (identical across undo=False and undo=True halves)."""
    team = Team(llm, cont_seed, params)
    user_msg = _review_prompt(pre_pause_state, held_reply, tool_results)
    review_text = await team.helper("Verifier", user_msg, review_env.copy(), read_only=True)
    return ReviewResult(
        text=review_text,
        failed=verdict_is_fail(review_text),
        ledger=team.ledger,
        chats=team.chats,
    )


async def run_branch_a(
    bundle: PauseBundle,
    llm: LLM,
    cont_seed: int,
    params: Params,
    *,
    undo: bool,
) -> tuple[CommitEpisodeRecord, list[dict]]:
    """Branch A (Alone): execute the held reply and continue."""
    assert bundle.held_reply is not None
    state, _ = apply_held_reply(
        bundle.pre_pause_state,
        bundle.held_reply,
        max_tool_chars=params.max_tool_chars,
        undo_enabled=undo,
    )
    team = Team(llm, cont_seed + SEED_STRIDE, params)
    final_text = await team.solve(state, revise_finished=False)
    assert isinstance(state.env, UndoableEnv)
    ep = CommitEpisodeRecord(
        benchmark=bundle.record.benchmark,
        query_id=bundle.record.query_id,
        group=bundle.record.group,
        pause_seed=bundle.record.pause_seed,
        branch="A",
        undo=undo,
        cont_seed=cont_seed,
        correct=state.env.is_correct(final_text),
        tokens=bundle.record.tokens + team.ledger.tokens,
        n_calls=bundle.record.n_calls + team.ledger.n_calls,
        truncated_calls=bundle.record.truncated_calls + team.ledger.truncated_calls,
        call_output_tokens=bundle.record.call_output_tokens + team.ledger.call_output_tokens,
        reused_a=False,
        review_failed=None,
        undo_calls=state.env.undo_calls,
        planned_write_ok=bundle.record.planned_write_ok,
        extra=state.env.extra(final_text, [state.env]),
    )
    return ep, team.chats


def reuse_a_after_pass(
    branch: str,
    a_record: CommitEpisodeRecord,
    review: ReviewResult,
    prefix: PauseRecord,
) -> CommitEpisodeRecord:
    """When B or C passes review, reuse A's continuation and add the review's tokens/calls."""
    a_cont_outputs = a_record.call_output_tokens[len(prefix.call_output_tokens) :]
    return CommitEpisodeRecord(
        benchmark=a_record.benchmark,
        query_id=a_record.query_id,
        group=a_record.group,
        pause_seed=a_record.pause_seed,
        branch=branch,
        undo=a_record.undo,
        cont_seed=a_record.cont_seed,
        correct=a_record.correct,
        tokens=a_record.tokens + review.ledger.tokens,
        n_calls=a_record.n_calls + review.ledger.n_calls,
        truncated_calls=a_record.truncated_calls + review.ledger.truncated_calls,
        call_output_tokens=(
            prefix.call_output_tokens + review.ledger.call_output_tokens + a_cont_outputs
        ),
        reused_a=True,
        review_failed=False,
        undo_calls=a_record.undo_calls,
        planned_write_ok=a_record.planned_write_ok,
        extra=dict(a_record.extra) | {"review_verdict": "PASS"},
    )


async def run_branch_b_after_fail(
    bundle: PauseBundle,
    review: ReviewResult,
    llm: LLM,
    cont_seed: int,
    params: Params,
    *,
    undo: bool,
) -> tuple[CommitEpisodeRecord, list[dict]]:
    """Branch B on FAIL: planned change is NOT executed; solver sees review and continues."""
    assert bundle.held_reply is not None
    state = bundle.pre_pause_state.copy()
    assert isinstance(state.env, UndoableEnv)
    state.env.undo_enabled = undo
    team = Team(llm, cont_seed + SEED_STRIDE, params)
    planned_summary = format_held_reply(bundle.held_reply, tool_results=None)
    extra = (
        f"You planned this change (it has not been made yet):\n{planned_summary}\n\n"
        f"A verifier checked your planned change and found problems:\n{review.text.strip()}\n\n"
        "The change was not made. Fix the problems and finish."
    )
    if undo:
        extra += (
            "\n\nNote: if you later make a write that you need to take back or redo, you have the "
            "`undo_last_change` tool available, which completely reverses your most recent write "
            "(including sent emails, deleted items, edits, and plots; call it more than once to undo "
            "multiple writes)."
        )
    final_text = await team.solve(state, extra=extra)
    ep = CommitEpisodeRecord(
        benchmark=bundle.record.benchmark,
        query_id=bundle.record.query_id,
        group=bundle.record.group,
        pause_seed=bundle.record.pause_seed,
        branch="B",
        undo=undo,
        cont_seed=cont_seed,
        correct=state.env.is_correct(final_text),
        tokens=bundle.record.tokens + review.ledger.tokens + team.ledger.tokens,
        n_calls=bundle.record.n_calls + review.ledger.n_calls + team.ledger.n_calls,
        truncated_calls=(
            bundle.record.truncated_calls + review.ledger.truncated_calls + team.ledger.truncated_calls
        ),
        call_output_tokens=(
            bundle.record.call_output_tokens
            + review.ledger.call_output_tokens
            + team.ledger.call_output_tokens
        ),
        reused_a=False,
        review_failed=True,
        undo_calls=state.env.undo_calls,
        planned_write_ok=bundle.record.planned_write_ok,
        extra=state.env.extra(final_text, [state.env]) | {"review_verdict": "FAIL"},
    )
    return ep, review.chats + team.chats


async def run_branch_c_after_fail(
    bundle: PauseBundle,
    post_write_state: State,
    review: ReviewResult,
    llm: LLM,
    cont_seed: int,
    params: Params,
    *,
    undo: bool,
) -> tuple[CommitEpisodeRecord, list[dict]]:
    """Branch C on FAIL: change was already executed; solver sees review (and undo if enabled)."""
    state = post_write_state.copy()
    assert isinstance(state.env, UndoableEnv)
    state.env.undo_enabled = undo
    team = Team(llm, cont_seed + SEED_STRIDE, params)
    extra = f"A verifier found problems:\n{review.text.strip()}\nFix them and finish."
    if undo:
        extra += (
            "\n\nNote: your change above has already been executed. If you need to take it back or redo "
            "it, you have the `undo_last_change` tool available, which completely reverses your most "
            "recent write (including sent emails, deleted items, edits, and plots; call it more than "
            "once to undo multiple writes)."
        )
    final_text = await team.solve(state, extra=extra)
    ep = CommitEpisodeRecord(
        benchmark=bundle.record.benchmark,
        query_id=bundle.record.query_id,
        group=bundle.record.group,
        pause_seed=bundle.record.pause_seed,
        branch="C",
        undo=undo,
        cont_seed=cont_seed,
        correct=state.env.is_correct(final_text),
        tokens=bundle.record.tokens + review.ledger.tokens + team.ledger.tokens,
        n_calls=bundle.record.n_calls + review.ledger.n_calls + team.ledger.n_calls,
        truncated_calls=(
            bundle.record.truncated_calls + review.ledger.truncated_calls + team.ledger.truncated_calls
        ),
        call_output_tokens=(
            bundle.record.call_output_tokens
            + review.ledger.call_output_tokens
            + team.ledger.call_output_tokens
        ),
        reused_a=False,
        review_failed=True,
        undo_calls=state.env.undo_calls,
        planned_write_ok=bundle.record.planned_write_ok,
        extra=state.env.extra(final_text, [state.env]) | {"review_verdict": "FAIL"},
    )
    return ep, review.chats + team.chats


async def run_branch_d(
    bundle: PauseBundle,
    llm: LLM,
    cont_seed: int,
    params: Params,
) -> tuple[CommitEpisodeRecord, list[dict]]:
    """Branch D (More compute, no reviewer): drop held reply; run sc (m=3) from pre_pause_state."""
    team = Team(llm, cont_seed, params)
    members = [bundle.pre_pause_state.copy() for _ in range(params.sc_m)]
    for m in members:
        assert isinstance(m.env, UndoableEnv)
        m.env.undo_enabled = False
    texts = await asyncio.gather(*(team.solve(m) for m in members))
    keys = [m.env.vote_key(t) for m, t in zip(members, texts, strict=True)]
    winner = majority_index(keys)
    win_env = members[winner].env
    assert isinstance(win_env, UndoableEnv)
    ep = CommitEpisodeRecord(
        benchmark=bundle.record.benchmark,
        query_id=bundle.record.query_id,
        group=bundle.record.group,
        pause_seed=bundle.record.pause_seed,
        branch="D",
        undo=False,
        cont_seed=cont_seed,
        correct=win_env.is_correct(texts[winner]),
        tokens=bundle.record.tokens + team.ledger.tokens,
        n_calls=bundle.record.n_calls + team.ledger.n_calls,
        truncated_calls=bundle.record.truncated_calls + team.ledger.truncated_calls,
        call_output_tokens=bundle.record.call_output_tokens + team.ledger.call_output_tokens,
        reused_a=False,
        review_failed=None,
        undo_calls=0,
        planned_write_ok=bundle.record.planned_write_ok,
        extra=win_env.extra(texts[winner], [m.env for m in members])
        | {"sc_vote_keys": keys, "sc_winner": winner},
    )
    return ep, team.chats
