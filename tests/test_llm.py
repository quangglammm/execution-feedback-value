"""The real client's request and retry logic, with the network call replaced by a stub."""

from __future__ import annotations

import asyncio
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


def client(monkeypatch, failures: int, **kwargs) -> tuple[OpenAICompatLLM, list[dict]]:
    """A client whose endpoint fails `failures` times, then answers; and the requests it received."""
    model, requests = OpenAICompatLLM("m", base_url="http://unused", **kwargs), []

    async def create(**args):
        requests.append(args)
        if len(requests) <= failures:
            raise ConnectionError("tunnel dropped")
        return RESPONSE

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


def test_sampling_settings_reach_the_server(monkeypatch):
    model, requests = client(monkeypatch, failures=0, top_p=0.8, top_k=20, presence_penalty=1.5)
    asyncio.run(model.chat([], seed=0))
    assert requests[0]["top_p"] == 0.8 and requests[0]["presence_penalty"] == 1.5
    assert requests[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}

    model, requests = client(monkeypatch, failures=0)
    asyncio.run(model.chat([], seed=0))
    assert "top_k" not in requests[0]["extra_body"]


def test_every_config_uses_the_same_sampling_settings():
    configs = [yaml.safe_load(p.read_text())["model"] for p in Path("configs").glob("*.yaml")]
    models = [build_llm(c) for c in configs]
    assert {(m.temperature, m.top_p, m.top_k, m.presence_penalty) for m in models} == {(0.7, 0.8, 20, 1.5)}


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
