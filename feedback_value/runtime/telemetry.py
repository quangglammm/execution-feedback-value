"""Soft step-1 telemetry for H3: cheap signals about how sure the agent was after step 1.

H3 compares a selector that sees the step-1 observation with one that sees only the agent's own
uncertainty. Every signal here is strictly causal: it is computed from step 1 alone (the thought,
the tool call, the observation), never from later steps or gold labels.

Two signals are read straight off the step-1 text, for free:

  * hedging: how many hedge words the thought contains (`count_hedges`);
  * entity_in_context: does the entity the agent says it found appear in what it actually saw
    (`entity_in_context`).

The other two need the model to *say* them (verbalized confidence, the hop-1 entity). We must not
touch the step-1 prompt or the state s1, because that would change every branched continuation. So
after step 1 we make one side call, the *probe*, on a COPY of the step-1 messages. The probe is
never appended to s1.

Probe cost rule: the probe's tokens are stored on the Step1Record as `probe_tokens` and are NOT part
of any episode's tokens. Any policy that uses probe-derived features (verbalized_confidence,
hop1_entity, entity_in_context) must be charged `probe_tokens` when budgets are matched.

The probe is asked after the tool has answered, so those features also carry information from the
environment. H3's uncertainty-only selector therefore leaves them out; they serve a side analysis only.

The token logprob mean and entropy (`Reply.logprob_mean`, `Reply.entropy_mean`, see
runtime/llm.py) are computed over the generated tokens of the single step-1 call only, not the probe.
The same call's logprobs are also saved token by token (`Reply.token_logprobs`), so that other
estimators can be computed after the runs.

P(True) is a second side call, made after the probe. It shows the model its own step 1 as plain text
(the thought and the tool call, NOT the observation), asks whether that step is correct, and reads
how likely the first generated token is "True" rather than "False". Because it never sees what the
environment returned, it measures the model's own doubt about its action, which is what H3's
uncertainty-only selector needs. Its cost is stored as `p_true_tokens`, apart from the probe's, and
is likewise in no episode's tokens: a policy that uses `p_true` must be charged it.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass

from feedback_value.records import Tokens
from feedback_value.runtime.llm import LLM, Reply, ToolCall

PROBE_SEED_OFFSET = 1_000_000  # probe seed = step-1 seed + this, so it never collides with a run seed
P_TRUE_SEED_OFFSET = 2_000_000  # the same for the P(True) call, and apart from the probe's seeds

PROBE_PROMPT = (
    "Pause the task for a moment. Do not call any tool. Answer in exactly two lines:\n"
    "ENTITY: <the key entity or value your first step found, or NONE>\n"
    "CONFIDENCE: <0-100, how likely you are to solve the task>"
)

P_TRUE_PROMPT = "Is the step you just took correct? Answer with one word: True or False."

# Short on purpose. Matched as whole words, case-insensitively, so "unlikely" does not count as "likely".
HEDGES = (
    "might",
    "maybe",
    "perhaps",
    "possibly",
    "probably",
    "likely",
    "unclear",
    "seems",
    "not sure",
    "i think",
    "i guess",
    "could be",
    "not certain",
)
_HEDGE_RE = re.compile(r"\b(?:" + "|".join(h.replace(" ", r"\s+") for h in HEDGES) + r")\b", re.IGNORECASE)


# ------------------------------------------------------------------ read off the text


def count_hedges(thought: str) -> tuple[int, float]:
    """(number of hedge expressions, hedges per word). An empty thought has no hedges: (0, 0.0)."""
    count = len(_HEDGE_RE.findall(thought))
    words = len(thought.split())
    return count, (count / words if words else 0.0)


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split())


def entity_in_context(entity: str | None, observation: str | None) -> bool | None:
    """Does `entity` appear verbatim in the observation (case and whitespace aside)?

    Quotes, asterisks and trailing punctuation around the entity are ignored (models write
    '"Paris".'), but punctuation inside it must match. None when there is nothing to check:
    no entity, or no observation because the agent called no tool.
    """
    if not entity or observation is None:
        return None
    needle = _normalise(entity.strip(" \t\"'`*.,;:!?()[]"))
    return needle in _normalise(observation) if needle else None


# ------------------------------------------------------------------ the probe


@dataclass
class ProbeResult:
    entity: str | None
    confidence: float | None  # 0-1
    tokens: Tokens


_ENTITY_RE = re.compile(r"entity\W*:[ \t*]*(.*)", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"confidence\W*:[ \t*]*(\d+(?:\.\d+)?)\s*(%?)", re.IGNORECASE)
_NO_ENTITY = {"", "none", "n/a", "na", "null", "unknown"}


def parse_probe(text: str) -> tuple[str | None, float | None]:
    """Pull (entity, confidence in 0-1) out of the probe reply; anything missing is None.

    Confidence was asked for on 0-100. A number with a decimal point and at most 1 ("0.8") is taken
    as already a fraction; anything else is divided by 100; above 100 is rejected as garbage.
    """
    entity = None
    if m := _ENTITY_RE.search(text):
        line = m.group(1).strip().strip("*`\"' ").strip()
        entity = None if line.rstrip(".").lower() in _NO_ENTITY else line
    confidence = None
    if m := _CONFIDENCE_RE.search(text):
        value = float(m.group(1))
        if "." in m.group(1) and value <= 1 and not m.group(2):
            confidence = value
        elif value <= 100:
            confidence = value / 100
    return entity, confidence


async def run_probe(llm: LLM, ledger, messages: list[dict], step1_seed: int) -> ProbeResult:
    """Ask the probe question on a copy of the step-1 chat. `messages` is left untouched.

    `ledger` is the probe's own Ledger (not step 1's), so the probe's tokens stay separate.
    """
    asked = copy.deepcopy(messages) + [{"role": "user", "content": PROBE_PROMPT}]
    reply: Reply = await ledger.chat(llm, asked, step1_seed + PROBE_SEED_OFFSET, None)
    entity, confidence = parse_probe(reply.text)
    return ProbeResult(entity, confidence, ledger.tokens)


# ------------------------------------------------------------------ P(True)


@dataclass
class PTrueResult:
    p_true: float | None  # None when the first token gave no True/False to compare
    tokens: Tokens


def p_true_from(token_logprobs: list[list] | None) -> float | None:
    """P(True) / (P(True) + P(False)) from the first generated token's logprobs.

    The mass of each word is summed over every variant of it among the token's alternatives plus the
    token actually sampled (" True", "true", ...), compared without whitespace and case. The sampled token
    is one of the alternatives when it is in the top k, and then it is not counted again. None when
    there are no logprobs or neither word appears.
    """
    if not token_logprobs:
        return None
    sampled, sampled_logprob, alternatives = token_logprobs[0]
    candidates = [(token, logprob) for token, logprob in alternatives]
    if sampled not in [token for token, _ in candidates]:
        candidates.append((sampled, sampled_logprob))
    mass = {"true": 0.0, "false": 0.0}
    for token, logprob in candidates:
        word = token.strip().casefold()
        if word in mass:
            mass[word] += math.exp(logprob)
    total = mass["true"] + mass["false"]
    return mass["true"] / total if total else None


def action_text(thought: str, call: ToolCall | None) -> str:
    """Step 1's action written out as plain text: the thought, then the tool call as name and raw arguments.

    Text, not a real tool_call message: some chat templates reject a tool call with no tool result after it.
    """
    parts = [thought.strip()] if thought.strip() else []
    if call is not None:
        parts.append(f"Tool call: {call.name}({call.arguments})")
    return "\n\n".join(parts) or "(no thought and no tool call)"


async def run_p_true(
    llm: LLM, ledger, messages: list[dict], step1_seed: int, thought: str, call: ToolCall | None
) -> PTrueResult:
    """Ask whether step 1 was correct, one token, without showing what it returned.

    `messages` is the chat as it was BEFORE step 1 (system prompt and question); there is no way to pass
    the observation. `ledger` is this call's own, so its tokens stay apart from step 1's and the probe's.
    """
    asked = copy.deepcopy(messages) + [
        {"role": "assistant", "content": action_text(thought, call)},
        {"role": "user", "content": P_TRUE_PROMPT},
    ]
    reply: Reply = await ledger.chat(
        llm, asked, step1_seed + P_TRUE_SEED_OFFSET, None, logprobs=True, max_tokens=1
    )
    return PTrueResult(p_true_from(reply.token_logprobs), ledger.tokens)
