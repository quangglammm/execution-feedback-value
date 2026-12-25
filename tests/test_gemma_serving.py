"""How the GPU script serves each model, and the change we made to Gemma's chat template."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

TEMPLATE = Path("configs/gemma4_chat_template.jinja")


def call(name: str, call_id: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": {"q": "x"}}}


SYSTEM, USER = {"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}
START = "<bos><|turn>system\nSYS<turn|>\n<|turn>user\nTASK<turn|>\n<|turn>model\n"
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
    assert prompt == (
        f"{START}THOUGHT{CALL}{answer('ONE')}<turn|>\n<|turn>user\nREVISE<turn|>\n<|turn>model\n"
    )


def test_a_final_answer_after_tool_results(render):
    done = [{"role": "assistant", "content": "DONE"}, {"role": "user", "content": "REVISE"}]
    prompt = render([SYSTEM, USER, *turn("THOUGHT", "a", "ONE"), *done])
    assert prompt == (
        f"{START}THOUGHT{CALL}{answer('ONE')}DONE<turn|>\n<|turn>user\nREVISE<turn|>\n<|turn>model\n"
    )


# ------------------------------------------------------------------ the serving script


@pytest.mark.parametrize(
    "stage, model, parser",
    [
        (["smoke", "2"], "Qwen/Qwen3.5-4B", "qwen3_coder"),
        (["smoke", "2", "gemma"], "google/gemma-4-E4B-it", "gemma4"),
        (["pilot"], "Qwen/Qwen3.5-9B", "qwen3_coder"),
        (["pilot", "4b"], "Qwen/Qwen3.5-4B", "qwen3_coder"),
        (["pilot", "gemma"], "google/gemma-4-E4B-it", "gemma4"),
    ],
)
def test_each_stage_serves_its_model_with_its_own_parsers(tmp_path, stage, model, parser):
    """Stand-ins for vllm (writes its arguments down and dies), curl (nothing is up) and sleep."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/serve_and_smoke.sh").write_text(Path("scripts/serve_and_smoke.sh").read_text())
    (tmp_path / "configs").symlink_to(Path("configs").resolve())
    fakes = {
        "vllm": f'printf "%s\\n" "$@" >{tmp_path}/args; exit 1',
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
    assert args[args.index("--quantization") + 1] == "fp8"
    assert ("--chat-template" in args) == (parser == "gemma4")
    if parser == "gemma4":
        assert (tmp_path / args[args.index("--chat-template") + 1]).exists()
        assert args[args.index("--limit-mm-per-prompt") + 1] == '{"image": 0, "audio": 0, "video": 0}'
