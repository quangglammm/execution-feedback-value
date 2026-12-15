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

The token logprob mean and entropy (`Reply.logprob_mean`, `Reply.entropy_mean`, see
runtime/llm.py) are computed over the generated tokens of the single step-1 call only, not the probe.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from feedback_value.records import Tokens
from feedback_value.runtime.llm import LLM, Reply

PROBE_SEED_OFFSET = 1_000_000  # probe seed = step-1 seed + this, so it never collides with a run seed

PROBE_PROMPT = (
    "Pause the task for a moment. Do not call any tool. Answer in exactly two lines:\n"
    "ENTITY: <the key entity or value your first step found, or NONE>\n"
    "CONFIDENCE: <0-100, how likely you are to solve the task>"
)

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
