"""A vLLM plugin that keeps Gemma 4 from thinking: it can never write the token that opens a thought.

Gemma 4 E4B sometimes thinks although thinking is off. We would pay for those tokens, but their text is in
no record. serve_and_smoke.sh loads this for Gemma only; why it is needed is in docs/gemma-pilot.md.

Only the opening token is blocked, not the closing one: if the model thinks without opening a thought, vLLM
still counts it as thinking, and the smoke test sees it. Written for vLLM 0.35.0, whose plugin interface may
still change.
"""

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

OPENS_A_THOUGHT = "<|channel>"


class NoThinking(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        from transformers import AutoTokenizer  # here, because vLLM wants this file quick to import

        tokenizer = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer)
        self.token_id = tokenizer.get_vocab()[OPENS_A_THOUGHT]  # a model without this token fails at startup

    def apply(self, logits, ctx):
        logits[:, self.token_id] = float("-inf")  # one row per reply being written: no request here may think
        return logits
