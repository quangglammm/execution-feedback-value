#!/usr/bin/env bash
# On the rented GPU box: serve the stage's model (Qwen3.5, Gemma 4 or Ministral 3) with vLLM, run one stage of M0, tar results/.
#
#   bash scripts/serve_and_smoke.sh smoke [N] [gemma|ministral]  # smoke test, N queries per benchmark (default 10; default model: the 4B)
#   bash scripts/serve_and_smoke.sh pilot [4b|gemma|ministral]   # M0 pilot on both benchmarks + pilot report (default: the 9B)
#   bash scripts/serve_and_smoke.sh control            # fault-injection run + the positive control built on it
#   bash scripts/serve_and_smoke.sh h1 [musique]       # the full H1 run (default: workbench), checked but NOT analysed
#   bash scripts/serve_and_smoke.sh commit_check [4b|9b] # dev-split commit-check run + summary (default: 4b)
#   bash scripts/serve_and_smoke.sh llm_router [4b|9b] [dev|eval]  # the LLM router's calls (default: 4b dev), NOT analysed
#
# Run the stages in this order and send back each tarball.
#
# Idempotent: reuses a server that is already up, and never kills one it did not start. Needs
# `uv sync --group workbench --group data`, data/workbench and data/musique (see docs/data.md) and
# `pip install "vllm>=0.17"` (or the vLLM docker image). Flags follow the vLLM recipe for
# each model (recipes.vllm.ai/Qwen/Qwen3.5-9B, recipes.vllm.ai/Google/gemma-4-E4B-it,
# recipes.vllm.ai/mistralai/Ministral-3-8B-Instruct-2512), plus FP8 and prefix caching.
set -euo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-smoke}"
N="${2:-10}"
PILOT="pilot" # names the pilot's configs (configs/<PILOT>_<benchmark>.yaml) and its folder (results/<PILOT>/)
case "$STAGE" in
  smoke)
    case "${3:-4b}" in
      4b) SMOKE="smoke" ;;
      gemma) SMOKE="smoke_gemma" ;;
      ministral) SMOKE="smoke_ministral" ;;
      *) echo "unknown smoke model $3 (4b | gemma | ministral)"; exit 2 ;;
    esac
    CONFIG="configs/${SMOKE}_workbench.yaml" ;;
  control) CONFIG="configs/h1_workbench_control.yaml" ;;
  pilot)
    case "${2:-9b}" in
      9b) ;;
      4b) PILOT="pilot_4b" ;;
      gemma) PILOT="pilot_gemma" ;;
      ministral) PILOT="pilot_ministral" ;;
      *) echo "unknown pilot model $2 (9b | 4b | gemma | ministral)"; exit 2 ;;
    esac
    CONFIG="configs/${PILOT}_workbench.yaml" ;;
  h1)
    BENCH="${2:-workbench}"
    case "$BENCH" in workbench | musique) ;; *) echo "unknown benchmark $BENCH (workbench | musique)"; exit 2 ;; esac
    CONFIG="configs/h1_$BENCH.yaml"
    # The evaluation queries are run once, so refuse if anything differs from the pre-registration.
    uv run python scripts/frozen_items.py --check docs/preregistration.md || exit 1 ;;
  commit_check)
    CC_MODEL="${2:-4b}"
    case "$CC_MODEL" in 4b | 9b) ;; *) echo "unknown commit_check model $CC_MODEL (4b | 9b)"; exit 2 ;; esac
    CONFIG="configs/commit_check_dev_${CC_MODEL}.yaml" ;;
  llm_router)
    LR_MODEL="${2:-4b}"
    LR_STAGE="${3:-dev}"
    case "$LR_MODEL" in 4b | 9b) ;; *) echo "unknown llm_router model $LR_MODEL (4b | 9b)"; exit 2 ;; esac
    case "$LR_STAGE" in dev | eval) ;; *) echo "unknown llm_router stage $LR_STAGE (dev | eval)"; exit 2 ;; esac
    CONFIG="configs/llm_router_${LR_MODEL}.yaml"
    # The prompt and the config are committed before the evaluation queries are sent (docs/llm-router.md).
    [ "$LR_STAGE" = dev ] || git diff --quiet HEAD -- "$CONFIG" feedback_value/llm_router ||
      { echo "commit $CONFIG and feedback_value/llm_router first"; exit 1; } ;;
  *) echo "unknown stage $STAGE (smoke | pilot | control | h1 | commit_check | llm_router)"; exit 2 ;;
esac
# Serve the model the stage's config asks for (a stage's two benchmarks use the same one).
MODEL="$(sed -n 's/^  name: *\([^ ]*\).*/\1/p' "$CONFIG")"
# How each model writes tool calls and thinking: the parsers its vLLM recipe gives.
case "$MODEL" in
  Qwen/*) MODEL_FLAGS=(--quantization fp8 --tool-call-parser qwen3_coder --reasoning-parser qwen3) ;; # needs vLLM >= 0.17.0
  google/gemma-4-*)
    # Our copy of the model's chat template puts a reply's text before its tool calls (see the top of that file).
    # Text only: images, audio and video off also skips the vision path, which crashed under FP8 in vLLM 0.23 to 0.32.
    MODEL_FLAGS=(--quantization fp8 --tool-call-parser gemma4 --reasoning-parser gemma4
      --chat-template configs/gemma4_chat_template.jinja --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}'
      --logits-processors no_thinking:NoThinking)
    export PYTHONPATH="$PWD/scripts/gpu${PYTHONPATH:+:$PYTHONPATH}" ;; # where vLLM finds no_thinking.py
  mistralai/Ministral-3-*)
    # Not the recipe's Mistral tokenizer: it refuses tool names with a dot (all of WorkBench's) and our
    # chat_template_kwargs. The model's own chat template gives the same tokens (docs/ministral-pilot.md). "hf" for
    # all three formats, because "auto" would pick Mistral's. The weights are already FP8, so no --quantization.
    MODEL_FLAGS=(--tokenizer-mode hf --config-format hf --load-format hf
      --tool-call-parser mistral --reasoning-parser mistral --language-model-only) ;;
  *) echo "no serving flags for $MODEL; add them here"; exit 2 ;;
esac
PORT=8000
LOG="results/vllm.log"
mkdir -p results

started_server=""
if curl -sf "http://localhost:$PORT/health" >/dev/null; then
  curl -sf "http://localhost:$PORT/v1/models" | grep -F "\"$MODEL\"" >/dev/null ||
    { echo "the server on :$PORT does not serve $MODEL; stop it first"; exit 1; }
  echo "vLLM already running on :$PORT with $MODEL, reusing it"
else
  # --quantization fp8     (in MODEL_FLAGS) FP8 weights, as in the paper's setup (needs an H100/L40S/4090-class GPU).
  # --max-model-len 32768  prompt + max_tokens must fit. WorkBench's tool specs alone are ~7.4k tokens and
  #                        max_tokens reserves 4096 (8192 for MuSiQue), so 16384 would leave
  #                        under 5k for 12 tool turns.
  # --enable-prefix-caching  the branches share step 1 and the prompt (on by default in vLLM V1; kept explicit).
  # --enable-prompt-tokens-details  report cache hits as usage.prompt_tokens_details.cached_tokens; without
  #                        it `cached` is always 0. Cost counts cached tokens as input either way.
  # --enable-auto-tool-choice  the model decides when to call a tool; MODEL_FLAGS above says how to read the call.
  # --default-chat-template-kwargs   thinking off by default, as in the configs (requests also send it).
  # If startup fails with "assert num_cache_lines >= batch", lower --max-cudagraph-capture-size (recipe note).
  # --max-num-seqs 128     more than the configs' concurrency of 64, so requests do not queue on the server.
  # --seed 0               a default; every request also sends its own seed.
  vllm serve "$MODEL" \
    --port "$PORT" --max-model-len 32768 --enable-prefix-caching --enable-prompt-tokens-details \
    --enable-auto-tool-choice "${MODEL_FLAGS[@]}" \
    --default-chat-template-kwargs '{"enable_thinking": false}' --max-num-seqs 128 --seed 0 \
    >"$LOG" 2>&1 &
  started_server=$!
  trap '[ -n "$started_server" ] && { kill "$started_server" 2>/dev/null || true; wait "$started_server" 2>/dev/null || true; }' EXIT
fi

echo "waiting for the server (up to 20 min: first start downloads and compiles)..."
for _ in $(seq 1 240); do
  curl -sf "http://localhost:$PORT/health" >/dev/null && break
  if [ -n "$started_server" ] && ! kill -0 "$started_server" 2>/dev/null; then
    echo "vLLM exited; last log lines:"; tail -20 "$LOG"; exit 1
  fi
  sleep 5
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "server never became healthy"; exit 1; }

status=0
case "$STAGE" in
  smoke)
    for bench in workbench musique; do
      uv run python scripts/smoke.py --config "configs/${SMOKE}_$bench.yaml" -n "$N" || status=1
    done ;;
  pilot)
    for bench in workbench musique; do
      uv run python -m feedback_value.h1.run --config "configs/${PILOT}_$bench.yaml" || status=1
      guard="$(sed -n 's/^ *max_tokens: *\([0-9]*\).*/\1/p' "configs/${PILOT}_$bench.yaml")"
      uv run python scripts/pilot_report.py --max-tokens "$guard" \
        --step1 "results/$PILOT/$bench.step1.jsonl" --episodes "results/$PILOT/$bench.episodes.jsonl" \
        --out "results/$PILOT/$bench.report.json" || status=1
    done ;;
  control)
    uv run python -m feedback_value.h1.run --config configs/h1_workbench_control.yaml || status=1
    c=results/h1/workbench_control
    uv run python scripts/check_run.py --config configs/h1_workbench_control.yaml || status=1
    uv run python -m feedback_value.h1.control --step1 $c.step1.jsonl --episodes $c.episodes.jsonl \
      --out results/h1/control.json || status=1 ;;
  h1)
    # A failed episode is not recorded, so a second pass runs only what the first one missed.
    for _ in 1 2; do
      status=0
      uv run python -m feedback_value.h1.run --config "$CONFIG" || status=1
      uv run python scripts/check_run.py --config "$CONFIG" && break || status=1
    done ;;
  commit_check)
    # Run twice so any single transient failed episode is retried cleanly on resume, then summarize.
    for _ in 1 2; do
      status=0
      uv run python -m feedback_value.commit_check.run --config "$CONFIG" || status=1
      [ $status -eq 0 ] && break
    done
    cc_dir="results/commit_check_${CC_MODEL}"
    uv run python -m feedback_value.commit_check.analyze \
      --pauses "$cc_dir/workbench.pauses.jsonl" \
      --episodes "$cc_dir/workbench.episodes.jsonl" \
      --out "$cc_dir/summary.json" || status=1 ;;
  llm_router)
    # A failed call is not recorded, so a second pass makes only the calls that the first one missed.
    for _ in 1 2; do
      status=0
      uv run python -m feedback_value.llm_router.run --config "$CONFIG" --stage "$LR_STAGE" && break || status=1
    done ;;
esac

tar czf "results-$(date +%Y%m%d-%H%M%S).tar.gz" results/
echo "wrote the tarball above; $STAGE status: $([ $status -eq 0 ] && echo PASSED || echo FAILED)"
exit $status
