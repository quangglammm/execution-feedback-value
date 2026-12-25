"""The real client's request and retry logic, with the network call replaced by a stub."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from feedback_value.h1.run import build_llm
from feedback_value.runtime import llm as llm_module
from feedback_value.runtime.llm import OpenAICompatLLM

RESPONSE = SimpleNamespace(
    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
    choices=[
        SimpleNamespace(
            logprobs=None, message=SimpleNamespace(content="hi", tool_calls=None), finish_reason="stop"
        )
    ],
)


def client(monkeypatch, failures: int, response=RESPONSE, **kwargs) -> tuple[OpenAICompatLLM, list[dict]]:
    """A client whose endpoint fails `failures` times, then answers; and the requests it received."""
    model, requests = OpenAICompatLLM("m", base_url="http://unused", **kwargs), []

    async def create(**args):
        requests.append(args)
        if len(requests) <= failures:
            raise ConnectionError("tunnel dropped")
        return response

    async def no_wait(_):
        return None

    monkeypatch.setattr(model._client.chat.completions, "create", create)
    monkeypatch.setattr(llm_module.asyncio, "sleep", no_wait)
    return model, requests


def test_logprobs_are_requested_only_by_calls_that_ask(monkeypatch):
    model, requests = client(monkeypatch, failures=0, logprobs=5)
    asyncio.run(model.chat([], seed=0))
    asyncio.run(model.chat([], seed=0, logprobs=True))
    assert "logprobs" not in requests[0] and requests[1]["top_logprobs"] == 5


def served_token(token: str, logprob: float, alternatives: list[tuple[str, float]] | None):
    top = None if alternatives is None else [SimpleNamespace(token=t, logprob=lp) for t, lp in alternatives]
    return SimpleNamespace(token=token, logprob=logprob, top_logprobs=top)


def response_with(logprobs) -> SimpleNamespace:
    choice = SimpleNamespace(
        logprobs=logprobs, message=SimpleNamespace(content="hi", tool_calls=None), finish_reason="stop"
    )
    return SimpleNamespace(usage=RESPONSE.usage, choices=[choice])


def test_token_logprobs_keep_every_token_its_logprob_and_its_alternatives(monkeypatch):
    content = [served_token("Hel", -0.25, [("Hel", -0.25), ("He", -2.5)]), served_token("lo", -0.5, None)]
    served = response_with(SimpleNamespace(content=content))
    model, _ = client(monkeypatch, failures=0, response=served, logprobs=5)
    reply = asyncio.run(model.chat([], seed=0, logprobs=True))
    assert reply.token_logprobs == [["Hel", -0.25, [["Hel", -0.25], ["He", -2.5]]], ["lo", -0.5, []]]
    assert json.loads(json.dumps(reply.token_logprobs)) == reply.token_logprobs  # saved and read back as is
    assert reply.logprob_mean == -0.375  # the summary numbers are still computed from the same tokens


def test_an_impossible_alternative_does_not_crash_the_entropy():
    served = [served_token("a", -0.5, [("a", -0.5), ("b", -0.5), ("c", -9999.0)])]
    assert llm_module.logprob_stats(served) == (-0.5, pytest.approx(math.log(2)))


def test_no_logprobs_from_the_server_means_none():
    for served in [None, SimpleNamespace(content=None), SimpleNamespace(content=[])]:
        assert llm_module._to_reply(response_with(served)).token_logprobs is None


def test_a_calls_own_max_tokens_reaches_the_server_and_the_others_keep_the_guard(monkeypatch):
    model, requests = client(monkeypatch, failures=0, max_tokens=2048)
    asyncio.run(model.chat([], seed=0))
    asyncio.run(model.chat([], seed=0, max_tokens=1))
    asyncio.run(model.chat([], seed=0, max_tokens=None))
    assert [r["max_tokens"] for r in requests] == [2048, 1, 2048]


def test_sampling_settings_reach_the_server(monkeypatch):
    model, requests = client(monkeypatch, failures=0, top_p=0.8, top_k=20, presence_penalty=1.5)
    asyncio.run(model.chat([], seed=0))
    assert requests[0]["top_p"] == 0.8 and requests[0]["presence_penalty"] == 1.5
    assert requests[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}

    model, requests = client(monkeypatch, failures=0)
    asyncio.run(model.chat([], seed=0))
    assert "top_k" not in requests[0]["extra_body"]


def test_every_config_uses_its_models_own_sampling_settings():
    # The LLM router runs no agents. docs/llm-router.md fixes its settings; test_llm_router.py checks them.
    paths = [p for p in Path("configs").glob("*.yaml") if not p.name.startswith("llm_router_")]
    configs = [yaml.safe_load(p.read_text())["model"] for p in paths]
    used = {}
    for config in configs:
        m = build_llm(config)
        used.setdefault(config["name"], set()).add((m.temperature, m.top_p, m.top_k, m.presence_penalty))
    assert used == {
        "Qwen/Qwen3.5-9B": {(0.7, 0.8, 20, 1.5)},
        "Qwen/Qwen3.5-4B": {(0.7, 0.8, 20, 1.5)},
        "google/gemma-4-E4B-it": {(1.0, 0.95, 64, 0.0)},
        "mistralai/Ministral-3-8B-Instruct-2512": {(0.15, 1.0, None, 0.0)},
    }


def test_retries_are_counted_and_the_sdk_adds_none_of_its_own(monkeypatch):
    model, requests = client(monkeypatch, failures=2)
    assert asyncio.run(model.chat([], seed=0)).text == "hi"
    assert len(requests) == 3 and model.retry_errors == ["ConnectionError: tunnel dropped"] * 2
    assert model._client.max_retries == 0


def test_the_last_failure_is_raised(monkeypatch):
    model, requests = client(monkeypatch, failures=99, max_retries=1)
    with pytest.raises(ConnectionError):
        asyncio.run(model.chat([], seed=0))
    assert len(requests) == 2
