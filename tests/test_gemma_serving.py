"""How the GPU script serves each model, the change we made to Gemma's chat template, and the plugin
that keeps it from thinking."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

TEMPLATE = Path("configs/gemma4_chat_template.jinja")


def call(name: str, call_id: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": {"q": "x"}}}


SYSTEM, USER = {"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}
START = "<bos><|turn>system\nSYS<turn|>\n<|turn>user\nTASK<turn|>\n<|turn>model\n"
REVISE = "<turn|>\n<|turn>user\nREVISE<turn|>\n<|turn>model\n"
CALL = '<|tool_call>call:email.search{q:<|"|>x<|"|>}<tool_call|>'


def answer(text: str) -> str:
    return f'<|tool_response>response:email.search{{value:<|"|>{text}<|"|>}}<tool_response|>'


def turn(text: str | None, call_id: str, result: str) -> list[dict]:
    return [
        {"role": "assistant", "content": text, "tool_calls": [call("email.search", call_id)]},
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


@pytest.fixture
def render():
    sandbox = pytest.importorskip("jinja2.sandbox")  # not a dependency of the project itself
    env = sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)  # as transformers does
    template = env.from_string(TEMPLATE.read_text())
    return lambda messages: template.render(messages=messages, add_generation_prompt=True, bos_token="<bos>")


def test_text_comes_before_its_tool_call_and_the_turn_stays_open(render):
    messages = [SYSTEM, USER, *turn("THOUGHT", "a", "ONE"), *turn("MORE", "b", "TWO")]
    assert render(messages) == f"{START}THOUGHT{CALL}{answer('ONE')}MORE{CALL}{answer('TWO')}"


def test_a_tool_call_without_text(render):
    assert render([SYSTEM, USER, *turn(None, "a", "ONE")]) == f"{START}{CALL}{answer('ONE')}"


def test_a_user_message_after_a_tool_result_closes_the_turn(render):
    prompt = render([SYSTEM, USER, *turn("THOUGHT", "a", "ONE"), {"role": "user", "content": "REVISE"}])
    assert prompt == f"{START}THOUGHT{CALL}{answer('ONE')}{REVISE}"


def test_a_final_answer_after_tool_results(render):
    done = [{"role": "assistant", "content": "DONE"}, {"role": "user", "content": "REVISE"}]
    prompt = render([SYSTEM, USER, *turn("THOUGHT", "a", "ONE"), *done])
    assert prompt == f"{START}THOUGHT{CALL}{answer('ONE')}DONE{REVISE}"


def test_the_next_prompt_begins_with_the_last_one_and_the_reply(render):
    """So the model sees its own past as it was, and vLLM's prefix cache keeps working."""
    before = [SYSTEM, USER, *turn("THOUGHT", "a", "ONE")]
    assert render([SYSTEM, USER, *turn("THOUGHT", "a", "ONE")]).startswith(
        f"{render([SYSTEM, USER])}THOUGHT{CALL}"
    )
    assert render([*before, *turn(None, "b", "TWO")]).startswith(f"{render(before)}{CALL}")


# ------------------------------------------------------------------ the plugin


def test_the_plugin_blocks_only_the_token_that_opens_a_thought(monkeypatch):
    """With stand-ins for vLLM and the tokenizer, which are installed only on the pod."""
    vllm, transformers = ModuleType("vllm_stub"), ModuleType("transformers")
    vllm.LogitsProcessor = object
    vocab = {"a": 0, "<|channel>": 2, "<channel|>": 3}
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda name: SimpleNamespace(get_vocab=lambda: vocab)
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample.logits_processor", vllm)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.syspath_prepend("scripts/gpu")
    monkeypatch.delitem(sys.modules, "no_thinking", raising=False)
    from no_thinking import NoThinking

    plugin = NoThinking(SimpleNamespace(model_config=SimpleNamespace(tokenizer="gemma")), None)
    logits = plugin.apply(np.ones((2, 4)), None)
    assert (logits[:, 2] == -np.inf).all() and (logits[:, [0, 1, 3]] == 1).all()


# ------------------------------------------------------------------ the serving script


@pytest.mark.parametrize(
    "stage, model, parser",
    [
        (["smoke", "2"], "Qwen/Qwen3.5-4B", "qwen3_coder"),
        (["smoke", "2", "gemma"], "google/gemma-4-E4B-it", "gemma4"),
        (["pilot"], "Qwen/Qwen3.5-9B", "qwen3_coder"),
        (["pilot", "4b"], "Qwen/Qwen3.5-4B", "qwen3_coder"),
        (["pilot", "gemma"], "google/gemma-4-E4B-it", "gemma4"),
        (["smoke", "2", "ministral"], "mistralai/Ministral-3-8B-Instruct-2512", "mistral"),
        (["pilot", "ministral"], "mistralai/Ministral-3-8B-Instruct-2512", "mistral"),
    ],
)
def test_each_stage_serves_its_model_with_its_own_parsers(tmp_path, stage, model, parser):
    """Stand-ins for vllm (writes its arguments down and dies), curl (nothing is up) and sleep."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/serve_and_smoke.sh").write_text(Path("scripts/serve_and_smoke.sh").read_text())
    (tmp_path / "configs").symlink_to(Path("configs").resolve())
    fakes = {
        "vllm": f'printf "%s\\n" "$@" >{tmp_path}/args; echo "$PYTHONPATH" >{tmp_path}/path; exit 1',
        "curl": "exit 1",
        "sleep": "/bin/sleep 0.2",
    }
    (tmp_path / "bin").mkdir()
    for name, body in fakes.items():
        (tmp_path / "bin" / name).write_text(f"#!/bin/bash\n{body}\n")
        (tmp_path / "bin" / name).chmod(0o755)
    env = os.environ | {"PATH": f"{tmp_path}/bin:{os.environ['PATH']}"}
    done = subprocess.run(
        ["bash", "scripts/serve_and_smoke.sh", *stage], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert "vLLM exited" in done.stdout, done.stdout + done.stderr
    args = (tmp_path / "args").read_text().splitlines()
    assert args[:2] == ["serve", model]
    assert args[args.index("--tool-call-parser") + 1] == parser
    if parser == "mistral":  # FP8 weights already; Mistral's own tokenizer refuses WorkBench's tool names
        assert "--quantization" not in args
        for part in ("tokenizer-mode", "config-format", "load-format"):
            assert args[args.index(f"--{part}") + 1] == "hf"
    else:
        assert args[args.index("--quantization") + 1] == "fp8"
    assert ("--chat-template" in args) == (parser == "gemma4")
    assert ("--logits-processors" in args) == (parser == "gemma4")
    if parser == "gemma4":
        assert args[args.index("--logits-processors") + 1] == "no_thinking:NoThinking"
        assert (tmp_path / "path").read_text().split(":")[0].strip().endswith("/scripts/gpu")
        assert (tmp_path / args[args.index("--chat-template") + 1]).exists()
        assert args[args.index("--limit-mm-per-prompt") + 1] == '{"image": 0, "audio": 0, "video": 0}'
