"""The model behind a one-method interface, plus a scripted fake for offline tests.

Everything the experiment needs from a call: the text, any tool calls, and an exact token count.
`max_tokens` is only a runaway guard: a call that hits it comes back with finish_reason "length"
and the caller counts it as truncated. It is never used to steer cost. The one exception is a call that
asks for its own `max_tokens` (the one-token P(True) call): that limit is the answer's size, not a guard.
"""

from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from feedback_value.records import Tokens


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON string, exactly as the model wrote it


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    tokens: Tokens
    finish_reason: str = "stop"  # "length" = cut off by the max_tokens guard
    logprob_mean: float | None = None
    entropy_mean: float | None = None
    # Token by token: [token, logprob, [[alternative, logprob], ...]] as plain lists, so it is saved as it is.
    token_logprobs: list[list] | None = None

    def message(self) -> dict:
        """This reply as an assistant message, ready to append to the history."""
        msg: dict = {"role": "assistant", "content": self.text or None}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return msg


class LLM(Protocol):
    # `max_tokens` replaces the configured runaway guard for this one call; None keeps the guard.
    async def chat(
        self,
        messages: list[dict],
        *,
        seed: int,
        tools: list[dict] | None = None,
        logprobs: bool = False,
        max_tokens: int | None = None,
    ) -> Reply: ...


# ------------------------------------------------------------------ real model


class OpenAICompatLLM:
    """Any OpenAI-compatible endpoint; we use a vLLM server."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str = "EMPTY",
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int | None = None,  # None = not sent, the server's default applies
        presence_penalty: float = 0.0,
        max_tokens: int = 2048,
        thinking: bool = False,
        logprobs: int = 0,  # top-k alternatives per token, for calls that ask; 0 = never request
        concurrency: int = 16,  # most requests in flight at once
        max_retries: int = 4,
    ) -> None:
        from openai import AsyncOpenAI

        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.logprobs = logprobs
        self.max_retries = max_retries
        self.retry_errors: list[str] = []  # why each retried attempt failed; its length is the retry count
        self._slots = asyncio.Semaphore(concurrency)
        # The SDK's own silent retries are off, so every retry goes through the loop below and is counted.
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)

    async def chat(
        self,
        messages: list[dict],
        *,
        seed: int,
        tools: list[dict] | None = None,
        logprobs: bool = False,
        max_tokens: int | None = None,
    ) -> Reply:
        args: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "presence_penalty": self.presence_penalty,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "seed": seed,
            # Qwen3-style chat templates read this switch; other templates ignore it.
            "extra_body": {"chat_template_kwargs": {"enable_thinking": self.thinking}},
        }
        if self.top_k is not None:
            args["extra_body"]["top_k"] = self.top_k  # a vLLM extension, not in the OpenAI API
        if tools:
            args["tools"] = tools
            args["tool_choice"] = "auto"
        if logprobs and self.logprobs:
            args |= {"logprobs": True, "top_logprobs": self.logprobs}

        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                async with self._slots:
                    response = await self._client.chat.completions.create(**args)
                return _to_reply(response)
            except Exception as e:
                if attempt == self.max_retries:
                    raise
                self.retry_errors.append(f"{type(e).__name__}: {e}")
                await asyncio.sleep(delay + random.random())
                delay *= 2
        raise AssertionError("unreachable")


def _to_reply(response) -> Reply:
    usage = response.usage
    if usage is None:
        raise RuntimeError("the server returned no usage; exact token accounting is required")
    choice = response.choices[0]
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    tokens = Tokens(
        input=usage.prompt_tokens,
        cached=getattr(prompt_details, "cached_tokens", None) or 0,
        output=usage.completion_tokens,
        thinking=getattr(completion_details, "reasoning_tokens", None) or 0,
    )
    generated = getattr(choice.logprobs, "content", None)
    logprob_mean, entropy_mean = logprob_stats(generated)
    calls = [
        ToolCall(c.id, c.function.name, c.function.arguments or "") for c in choice.message.tool_calls or []
    ]
    return Reply(
        text=choice.message.content or "",
        tool_calls=calls,
        tokens=tokens,
        finish_reason=choice.finish_reason or "unknown",
        logprob_mean=logprob_mean,
        entropy_mean=entropy_mean,
        token_logprobs=token_logprob_rows(generated),
    )


def token_logprob_rows(generated) -> list[list] | None:
    """The server's per-token logprobs as [token, logprob, [[alternative, logprob], ...]] plain lists."""
    if not generated:
        return None
    return [
        [tok.token, tok.logprob, [[alt.token, alt.logprob] for alt in tok.top_logprobs or []]]
        for tok in generated
    ]


def logprob_stats(token_logprobs) -> tuple[float | None, float | None]:
    """Mean logprob of the sampled tokens, and mean entropy of the renormalised top-k alternatives."""
    if not token_logprobs:
        return None, None
    logprobs, entropies = [], []
    for tok in token_logprobs:
        logprobs.append(tok.logprob)
        alts = [a.logprob for a in tok.top_logprobs or []]
        if alts:
            top = max(alts)
            weights = [math.exp(a - top) for a in alts]
            total = sum(weights)
            # A server can report -9999 for "impossible"; its weight is 0 and adds nothing (and log(0) fails).
            entropies.append(-sum((w / total) * math.log(w / total) for w in weights if w > 0))
    mean_entropy = sum(entropies) / len(entropies) if entropies else None
    return sum(logprobs) / len(logprobs), mean_entropy


# ------------------------------------------------------------------ fake model for tests


@dataclass
class FakeReply:
    """What a test script returns for one call."""

    text: str = ""
    tool_calls: list[tuple[str, str]] = field(default_factory=list)  # (tool name, JSON arguments)
    finish_reason: str = "stop"
    cached: int = 0
    thinking: int = 0
    token_logprobs: list[list] | None = None  # as Reply.token_logprobs, for tests that script the logprobs


def _fake_tokens(text: str) -> int:
    return (len(text) + 3) // 4


class FakeLLM:
    """Offline stand-in. `script(messages, tools, seed)` returns a str or a FakeReply.

    Usage is invented but consistent: input counts every character of the prompt (messages and
    tool specs), output counts the reply, so token totals can be checked by hand in tests.
    """

    def __init__(self, script: Callable[[list[dict], list[dict] | None, int], str | FakeReply]) -> None:
        self.script = script
        self.calls: list[tuple[list[dict], int]] = []  # (messages as sent, seed), for assertions
        self.asked_logprobs: list[bool] = []  # per call: did it ask for logprobs?
        self.asked_max_tokens: list[int | None] = []  # per call: the limit it asked for, None = the guard
        self.usage: list[Tokens] = []  # tokens of each call, to check the ledger against

    async def chat(
        self,
        messages: list[dict],
        *,
        seed: int,
        tools: list[dict] | None = None,
        logprobs: bool = False,
        max_tokens: int | None = None,
    ) -> Reply:
        self.calls.append((list(messages), seed))
        self.asked_logprobs.append(logprobs)
        self.asked_max_tokens.append(max_tokens)
        scripted = self.script(messages, tools, seed)
        fake = FakeReply(scripted) if isinstance(scripted, str) else scripted
        calls = [ToolCall(f"call_{len(self.calls)}_{i}", n, a) for i, (n, a) in enumerate(fake.tool_calls)]
        prompt = sum(_fake_tokens(str(m)) for m in messages) + (_fake_tokens(str(tools)) if tools else 0)
        output = _fake_tokens(fake.text) + sum(_fake_tokens(n + a) for n, a in fake.tool_calls)
        finish_reason = fake.finish_reason
        if max_tokens is not None and output >= max_tokens:  # like a real server: cut at the limit, "length"
            output, finish_reason = max_tokens, "length"
        tokens = Tokens(prompt, min(fake.cached, prompt), output + fake.thinking, fake.thinking)
        self.usage.append(tokens)
        return Reply(fake.text, calls, tokens, finish_reason, token_logprobs=fake.token_logprobs)
