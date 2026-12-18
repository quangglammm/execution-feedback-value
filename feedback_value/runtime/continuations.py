"""The eight candidate continuations, and the function that runs one and scores it.

Each candidate takes a State, uses it up, and returns an `Episode`. The State may be s1 (the
branched arm) or a fresh start (the native arm: `state.started` is False). Candidates never
touch the caller's State: `run_episode` hands them a deep copy.

Design choices that matter for the comparison:
  * A candidate's helpers (planner, verifier, ...) are read-only: only the solver, the judge
    and the synthesizer may change the environment.
  * Every model call is counted by the Team's Ledger, so a candidate's cost is the sum of what
    it actually spent. The shared step-1 tokens are added once, in `run_episode`.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from feedback_value.records import CANDIDATES, EpisodeRecord, Step1Record, Tokens
from feedback_value.runtime.agent import Ledger, State, run_agent
from feedback_value.runtime.envs.base import Env, Query
from feedback_value.runtime.llm import LLM
from feedback_value.runtime.prompts import acting_note, system_prompt

REVISE_MESSAGE = "Review your work above and give your final answer."
SEED_STRIDE = 10_000  # each agent in an episode gets its own request seed: seed + STRIDE * agent_number


@dataclass(frozen=True)
class Params:
    """Candidate sizes and loop limits. Frozen before the pilot, so they are part of the design."""

    sc_m: int = 3  # self-consistency members
    verifier_loops: int = 2  # verify -> fix rounds
    debate_rounds: int = 2
    max_subtasks: int = 3  # two-level team
    dag_nodes: int = 4  # random DAG: readers + one acting sink
    dag_edges: int = 2
    dag_seed: int = 0  # the DAG is the same for every query
    max_turns: int = 12  # tool-use turns per agent run
    max_tool_chars: int = 2000  # tool output cut-off (a runaway guard, like max_tokens)


@dataclass
class Episode:
    final_text: str
    env: Env  # the environment the answer is scored against
    forks: list[Env]  # every environment the episode used (several only for self-consistency)
    ledger: Ledger = field(default_factory=Ledger)
    chats: list[dict] = field(default_factory=list)  # every agent's full chat, for the transcript file
    votes: dict | None = None  # self-consistency only: every member's vote key and the winner


# ------------------------------------------------------------------ helpers shared by candidates


class Team:
    """One episode's worth of agents: numbers them (for seeds) and counts their tokens."""

    def __init__(self, llm: LLM, seed: int, params: Params) -> None:
        self.llm = llm
        self.seed = seed
        self.params = params
        self.ledger = Ledger()
        self.chats: list[dict] = []  # {"agent": role, "messages": [...]}, in starting order
        self._agents_started = 0

    def _next_seed(self) -> int:
        # Called before an agent's first await, so the numbering is the same on every run.
        self._agents_started += 1
        return self.seed + SEED_STRIDE * (self._agents_started - 1)

    async def solve(self, state: State, *, extra: str = "", revise_finished: bool = True) -> str:
        """Let the solver (whose chat is in state.messages) carry on, optionally after a new message.

        `extra` is always something other agents wrote, so it comes with a note on the tools they
        could not see.

        A solver that already answered is asked to review and answer again, unless
        `revise_finished` is False, in which case its answer stands and costs nothing.
        """
        if state.finished and not extra:
            if not revise_finished:
                return state.messages[-1]["content"] or ""
            state.messages.append({"role": "user", "content": REVISE_MESSAGE})
        elif extra:
            note = acting_note(hidden_tools(state.env))
            state.messages.append({"role": "user", "content": f"{extra}\n\n{note}" if note else extra})
        return await self._run("Solver", state.messages, state.env, read_only=False)

    async def helper(self, role: str, user: str, env: Env, *, read_only: bool = True, **fmt: object) -> str:
        """A fresh agent with its own short chat (planner, verifier, critic, ...)."""
        system = system_prompt(
            env.domain, env.preamble, role, read_only=read_only, hidden_tools=hidden_tools(env), **fmt
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return await self._run(role, messages, env, read_only=read_only)

    async def _run(self, role: str, messages: list[dict], env: Env, *, read_only: bool) -> str:
        # run_agent extends `messages` in place, so a solver called again is still the same one chat.
        if not any(chat["messages"] is messages for chat in self.chats):
            self.chats.append({"agent": role, "messages": messages})
        return await run_agent(
            self.llm,
            self.ledger,
            messages,
            env,
            seed=self._next_seed(),
            max_turns=self.params.max_turns,
            max_tool_chars=self.params.max_tool_chars,
            read_only=read_only,
        )

    def episode(self, text: str, state: State, forks: list[Env] | None = None) -> Episode:
        return Episode(text, state.env, forks or [state.env], self.ledger, self.chats)


def hidden_tools(env: Env) -> list[str]:
    """Names of the tools the acting agent has and a read-only helper does not (WorkBench's writes)."""
    visible = {t["function"]["name"] for t in env.tool_specs(read_only=True)}
    every = [t["function"]["name"] for t in env.tool_specs(read_only=False)]
    return [name for name in every if name not in visible]


def problem(state: State, *sections: str) -> str:
    """What a helper is shown: the question, then any extra sections (progress, plans, replies)."""
    question = state.messages[1]["content"]  # "Problem:\n..." (message 0 is the system prompt)
    return "\n\n".join(s for s in (question, *sections) if s)


def render_trajectory(messages: list[dict], *, hide_messages: bool = False) -> str:
    """The chat after the question, as readable text for a helper.

    With `hide_messages`, what others wrote to the agent is replaced by a neutral marker, which
    still shows where one attempt ends and the next begins.
    """
    lines = []
    for msg in messages[2:]:
        if msg["role"] == "assistant":
            if msg.get("content"):
                lines.append(msg["content"].strip())
            for call in msg.get("tool_calls") or []:
                lines.append(f"Tool call: {call['function']['name']}({call['function']['arguments']})")
        elif msg["role"] == "tool":
            lines.append(f"Tool result: {msg['content']}")
        elif hide_messages:
            lines.append("[The agent was asked to continue]")
        else:
            lines.append(f"[Message to the agent] {msg['content']}")
    return "\n".join(lines)


def progress(state: State) -> str:
    """The first agent's work so far, or "" if it has not started (the native arm)."""
    if not state.started:
        return ""
    return (
        "Progress so far (the first agent's work on this task). The tool calls listed here have already "
        "been executed; do not repeat the ones that change data. Nothing else has been done: an action "
        "that is only planned or proposed still has to be carried out.\n" + render_trajectory(state.messages)
    )


def replies(role: str, texts: list[str]) -> str:
    """Other agents' answers as they appear in a prompt."""
    body = "\n\n".join(f"[Agent {i + 1}: {role}]\n{t.strip()}" for i, t in enumerate(texts))
    return "Responses from other agents:\n\n" + body


def majority_index(keys: list[str]) -> int:
    """Index of the first member holding the most common key (ties go to the earliest)."""
    counts = Counter(keys)
    top = max(counts.values())
    return next(i for i, k in enumerate(keys) if counts[k] == top)


def verdict_is_fail(text: str) -> bool:
    match = re.search(r"VERDICT:\s*(PASS|FAIL)", text, re.IGNORECASE)
    return bool(match) and match.group(1).upper() == "FAIL"  # no parseable verdict counts as pass


# ------------------------------------------------------------------ the eight candidates


async def alone(state: State, llm: LLM, seed: int, params: Params) -> Episode:
    """Just keep going. If step 1 already answered, that answer stands and costs nothing more."""
    team = Team(llm, seed, params)
    text = await team.solve(state, revise_finished=False)
    return team.episode(text, state)


async def sc(state: State, llm: LLM, seed: int, params: Params) -> Episode:
    """Self-consistency: m independent continuations, each on its own copy of the world; majority vote."""
    team = Team(llm, seed, params)
    members = [state.copy() for _ in range(params.sc_m)]
    texts = await asyncio.gather(*(team.solve(m) for m in members))
    keys = [m.env.vote_key(t) for m, t in zip(members, texts, strict=True)]
    winner = majority_index(keys)
    episode = team.episode(texts[winner], members[winner], forks=[m.env for m in members])
    episode.votes = {"sc_vote_keys": keys, "sc_winner": winner}  # to tell a real majority from a tie-break
    return episode


async def planner_executor(state: State, llm: LLM, seed: int, params: Params) -> Episode:
    """A read-only planner writes a plan for the rest of the work; the solver follows it."""
    team = Team(llm, seed, params)
    plan = await team.helper("Planner", problem(state, progress(state)), state.env)
    text = await team.solve(
        state, extra=f"A planner proposes this plan for the remaining work:\n{plan.strip()}"
    )
    return team.episode(text, state)


async def verifier(state: State, llm: LLM, seed: int, params: Params) -> Episode:
    """A read-only verifier checks the work; on FAIL the solver fixes it. Up to `verifier_loops` rounds."""
    team = Team(llm, seed, params)
    loops = params.verifier_loops
    if state.started:  # check s1 first
        review = await team.helper("Verifier", problem(state, progress(state)), state.env)
        loops -= 1
        feedback = (
            f"A verifier checked your work so far:\n{review.strip()}" if verdict_is_fail(review) else ""
        )
        if state.finished and not feedback:  # already answered, and the verifier is happy
            return team.episode(state.messages[-1]["content"] or "", state)
        text = await team.solve(state, extra=feedback, revise_finished=False)
    else:
        text = await team.solve(state)

    for _ in range(loops):
        # Earlier reviews are hidden: a verifier that saw an old "VERDICT: FAIL" judged that review
        # instead of the attempt, and failed work it called correct (MuSiQue smoke, 2026-12-18).
        attempt = "Latest attempt:\n" + render_trajectory(state.messages, hide_messages=True)
        review = await team.helper("Verifier", problem(state, attempt), state.env)
        if not verdict_is_fail(review):
            break
        text = await team.solve(
            state, extra=f"A verifier found problems:\n{review.strip()}\nFix them and finish."
        )
    return team.episode(text, state)


async def critic(state: State, llm: LLM, seed: int, params: Params) -> Episode:
    """A read-only critic reviews the work so far; the solver then continues with the critique."""
    team = Team(llm, seed, params)
    if state.started:
        work = progress(state)
    else:  # nothing to critique yet: let the solver make a first attempt
        await team.solve(state)
        work = "Work to critique:\n" + render_trajectory(state.messages)
    critique = await team.helper("Critic", problem(state, work), state.env)
    text = await team.solve(state, extra=f"A critic reviewed your work:\n{critique.strip()}")
    return team.episode(text, state)


async def two_level(state: State, llm: LLM, seed: int, params: Params) -> Episode:
    """A manager splits the work, read-only specialists each take a piece, a synthesizer finishes."""
    team = Team(llm, seed, params)
    seen = progress(state)
    plan = await team.helper("Manager", problem(state, seen), state.env, max_subtasks=params.max_subtasks)
    found = re.findall(r"^\s*SUBTASK\s*\d*\s*[:.-]\s*(.+)$", plan, re.IGNORECASE | re.MULTILINE)
    subtasks = ([s.strip() for s in found] or [plan.strip()])[: params.max_subtasks]
    reports = await asyncio.gather(
        *(team.helper("Specialist", problem(state, seen, f"Your subtask: {s}"), state.env) for s in subtasks)
    )
    inbox = replies("Specialist", list(reports))
    text = await team.helper("Synthesizer", problem(state, seen, inbox), state.env, read_only=False)
    return team.episode(text, state)


async def debate(state: State, llm: LLM, seed: int, params: Params) -> Episode:
    """Two read-only debaters propose and critique for a few rounds; a judge decides and acts."""
    team = Team(llm, seed, params)
    seen = progress(state)
    proposals: list[str] = []
    for _ in range(params.debate_rounds):
        previous = replies("Debater", proposals) if proposals else ""
        proposals = list(
            await asyncio.gather(
                *(team.helper("Debater", problem(state, seen, previous), state.env) for _ in range(2))
            )
        )
    final = replies("Debater", proposals)
    text = await team.helper("Judge", problem(state, seen, final), state.env, read_only=False)
    return team.episode(text, state)


def random_dag(params: Params) -> tuple[list[str], list[tuple[int, int]]]:
    """Roles and edges of the random team. The last node is the acting solver.

    Readers get random roles and `dag_edges` random forward edges; every reader nobody reads
    feeds the solver. Seeded by `dag_seed` only, so every query faces the same team.
    """
    rng = random.Random(params.dag_seed)
    n_readers = params.dag_nodes - 1
    order = list(range(n_readers))
    rng.shuffle(order)
    possible = [(order[i], order[j]) for i in range(n_readers) for j in range(i + 1, n_readers)]
    edges = rng.sample(possible, min(params.dag_edges, len(possible)))
    roles = [rng.choice(["Planner", "Critic", "Specialist"]) for _ in range(n_readers)] + ["Solver"]
    unread = [i for i in range(n_readers) if not any(src == i for src, _ in edges)]
    return roles, edges + [(i, n_readers) for i in unread]


async def random_dag_team(state: State, llm: LLM, seed: int, params: Params) -> Episode:
    """A fixed random wiring of read-only readers that feed the solver."""
    team = Team(llm, seed, params)
    seen = progress(state)
    roles, edges = random_dag(params)
    sink = len(roles) - 1
    outputs: dict[int, str] = {}

    async def run_node(n: int, inbox: str) -> str:
        if n == sink:
            return await team.solve(state, extra=inbox)
        return await team.helper(roles[n], problem(state, seen, inbox), state.env)

    while len(outputs) < len(roles):  # run every node whose inputs are all ready, together
        ready = [
            n for n in range(len(roles)) if n not in outputs and all(s in outputs for s, d in edges if d == n)
        ]
        jobs = []
        for n in ready:
            inbox = [outputs[s] for s, d in edges if d == n]
            jobs.append(run_node(n, replies("Agent", inbox) if inbox else ""))
        outputs.update(zip(ready, await asyncio.gather(*jobs), strict=True))
    text = outputs[sink]
    return team.episode(text, state)


Candidate = Callable[[State, LLM, int, Params], Awaitable[Episode]]
CANDIDATE_FUNCTIONS: dict[str, Candidate] = {
    "alone": alone,
    "sc": sc,
    "planner_executor": planner_executor,
    "verifier": verifier,
    "critic": critic,
    "two_level": two_level,
    "debate": debate,
    "random_dag": random_dag_team,
}
assert tuple(CANDIDATE_FUNCTIONS) == CANDIDATES


# ------------------------------------------------------------------ run and score one episode


async def run_episode(
    candidate: str,
    start: State,
    llm: LLM,
    seed: int,
    params: Params,
    *,
    query: Query,
    benchmark: str,
    step1: Step1Record | None,
    transcripts: str | Path | None = None,
) -> EpisodeRecord:
    """Run one candidate from `start` and score it. `start` itself is never modified.

    Branched arm: `start` is s1 and `step1` is its record, so the episode's tokens include the
    shared step-1 tokens (a fair total next to a native episode that paid for its own step 1).
    Native arm: `start` is a fresh state and `step1` is None.

    With `transcripts`, every agent's chat is appended to that JSONL file. It is for reading what
    went wrong; the analysis never uses it, so it is not part of the record.
    """
    episode = await CANDIDATE_FUNCTIONS[candidate](start.copy(), llm, seed, params)
    tokens = episode.ledger.tokens + (step1.tokens if step1 else Tokens())
    record = EpisodeRecord(
        benchmark=benchmark,
        query_id=query.id,
        arm="branch" if step1 else "native",
        candidate=candidate,
        seed=seed,
        step1_seed=step1.step1_seed if step1 else None,
        correct=episode.env.is_correct(episode.final_text),
        tokens=tokens,
        n_calls=episode.ledger.n_calls + (1 if step1 else 0),
        truncated_calls=episode.ledger.truncated_calls + (1 if step1 and step1.truncated else 0),
        call_output_tokens=([step1.tokens.output] if step1 else []) + episode.ledger.call_output_tokens,
        fault_injected=bool(step1 and step1.fault_injected),
        answer=episode.env.final_answer(episode.final_text),
        extra=episode.env.extra(episode.final_text, episode.forks) | (episode.votes or {}),
    )
    if transcripts:
        save_transcript(transcripts, record, episode.chats)
    return record


def save_transcript(path: str | Path, record: EpisodeRecord, chats: list[dict]) -> None:
    """One line per episode: which episode it was, whether it was correct, and every agent's chat."""
    keys = ("query_id", "arm", "candidate", "seed", "step1_seed", "correct")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as f:
        f.write(json.dumps({k: getattr(record, k) for k in keys} | {"chats": chats}) + "\n")
