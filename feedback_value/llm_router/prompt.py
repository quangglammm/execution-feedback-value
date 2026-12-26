"""What the reading model is asked, and how its written answer is read (docs/llm-router.md, "The prompt").

The model sees the task, or the task and step 1, and picks one of the eight candidates. The two prompts differ
only in the "First step" part. `prompt_hash` names the exact wording: the evaluation queries are only sent
once the hash of the wording that passed the dev checks is in the config.
"""

from __future__ import annotations

import hashlib
import json
import re

from feedback_value.records import CANDIDATES, Step1Record

ASKS = ("score", "write")  # one number at once, or a short explanation that ends in a number

ROLE = (
    "You assign work to AI agents. All roles use the same model. One agent has already taken the first step "
    "of the task below; the step itself may or may not be shown to you. Every option continues from that "
    "first step, and every role can see it. Every role can look things up; only whoever finishes the task "
    "can change anything. Choose who should finish the task. Judge only how likely each option is to give a "
    "correct result, not its speed or cost."
)

# What each candidate does (runtime/continuations.py), with nothing about its accuracy or cost.
OPTIONS = {
    "alone": "The agent continues and finishes the task directly, with no other agents.",
    "sc": "Three copies of the agent continue separately, and the most common result is kept.",
    "planner_executor": "A planner writes a plan for the remaining work, and the agent carries it out.",
    "verifier": (
        "A verifier checks the work so far, then checks again after the agent's attempt; if it rejects "
        "either, the agent fixes it."
    ),
    "critic": "A critic reviews the work so far, and the agent uses that review to finish the task.",
    "two_level": (
        "A manager splits the remaining work among up to three specialists, and a separate agent combines "
        "their reports and finishes the task."
    ),
    "debate": (
        "Two debaters propose how to finish and critique each other's proposals, and a judge decides and "
        "finishes the task."
    ),
    "random_dag": (
        "A specialist reports on the task, two critics independently review that report, and the agent uses "
        "their reviews to finish the task."
    ),
}
assert tuple(OPTIONS) == CANDIDATES  # option 1 is the first candidate, and so on

QUESTION = {
    "score": (
        "Which option is most likely to complete this task correctly? "
        "Answer with a single digit from 1 to 8 and nothing else."
    ),
    "write": (
        "Which option is most likely to complete this task correctly? Explain in at most three sentences. "
        'Then, on its own final line, write only "Answer: <number>", with a number from 1 to 8.'
    ),
}

_ANSWER = re.compile(r"^[^\w\n]*answer[^\w\n]*([1-8])[^\w\n]*$", re.IGNORECASE | re.MULTILINE)
# The model often puts it straight after its last sentence. Then the colon is required and nothing may follow.
_ANSWER_AT_END = re.compile(r"\banswer[^\w\n]*:[^\w\n]*([1-8])\W*$", re.IGNORECASE)


def first_step(record: Step1Record) -> str:
    """Step 1 as text: what the agent wrote, its tool call, and the result as the agent saw it."""
    lines = [record.thought.strip()] if record.thought.strip() else []
    if record.tool_name is not None:
        lines.append(f"Tool call: {record.tool_name}({record.tool_args or ''})")
        lines.append(f"Tool result: {record.observation or ''}")
    return "First step:\n" + "\n".join(lines)


def build_messages(record: Step1Record, *, ask: str, sees_step1: bool, preamble: str = "") -> list[dict]:
    options = "\n".join(f"{i}. {text}" for i, text in enumerate(OPTIONS.values(), start=1))
    system = f"{preamble} {ROLE}".strip() + "\n" + options
    parts = [f"Task:\n{record.query}", first_step(record) if sees_step1 else "", QUESTION[ask]]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(p for p in parts if p)},
    ]


def parse_answer(text: str) -> int | None:
    """The candidate's index from the "Answer: <number>" that ends the reply, or else from the last line of
    that form. None if there is neither."""
    found = _ANSWER_AT_END.findall(text) or _ANSWER.findall(text)
    return int(found[-1]) - 1 if found else None


def prompt_hash(preambles: dict[str, str]) -> str:
    """Changes with any change to the wording, the options, their order or the layout."""
    example = Step1Record("b", "q", "QUERY", 0, "THOUGHT", "TOOL", "ARGS", "RESULT", {}, None)
    prompts = [
        build_messages(example, ask=ask, sees_step1=sees, preamble=preambles[benchmark])
        for benchmark in sorted(preambles)
        for ask in ASKS
        for sees in (False, True)
    ]
    return hashlib.sha256(json.dumps(prompts).encode()).hexdigest()[:16]
