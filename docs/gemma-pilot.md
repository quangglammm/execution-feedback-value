# Smoke test and pilot for the replication model, Gemma 4 E4B

Status: **configs and rules approved 2026-12-25; nothing has been run.** This comes before the replication's
pre-registration. It uses dev queries only and says nothing about H1.

## What it decides

[PLAN.md](PLAN.md) chose Gemma 4 E4B on 2026-12-20, before any run of it, with Ministral 3 8B as the fallback "if E4B
cannot be served or pilots outside 40-60%". Fixed before the run:

| Result | What we do |
|---|---|
| Smoke fails | Fix the serving and run it again. If it cannot be served at FP8 on the L40S: Ministral 3 8B |
| `alone` is in 40-60% on both benchmarks | Use Gemma for both |
| In 40-60% on WorkBench only | Use Gemma for WorkBench, which decides H1. Whether to run MuSiQue is decided with the pre-registration |
| Outside 40-60% on WorkBench | Pilot Ministral 3 8B |
| 0.5% or more of the calls cut off on a benchmark | Read those calls first. Repetition loops are not cured by a larger limit |

As in the first pilots, the band is applied to the point estimate. With 60 queries its 95% interval is about +-12
points, so a result near an edge is weak evidence either way.

We do not compare its accuracy with Qwen's: the replication asks about Delta_info, not which model is better.

## Settings

Same dev queries, candidates (alone, sc, verifier), R, prompts, turn limits and `max_tokens` as the 4B pilot. Different:

| Setting | Gemma 4 E4B | Why |
|---|---|---|
| Sampling | temperature 1.0, top_p 0.95, top_k 64, no presence penalty | [The model card](https://huggingface.co/google/gemma-4-E4B-it) gives one setting for all uses. The plan uses each model's own |
| Tool and reasoning parser | `gemma4` for both | [vLLM's recipe](https://recipes.vllm.ai/Google/gemma-4-E4B-it); both are in the pinned vLLM 0.35.0 |
| Chat template | `configs/gemma4_chat_template.jinja` | Google's own, with one change (below) |
| Images, audio, video | off | We send text only |

**Why the template is changed.** When a reply has both text and a tool call, Google's template and vLLM's write the text
*after* the tool result, close the turn, and do not open a new one. The model would then be asked to go on from a
finished turn. In the 4B's transcripts of commit-check dev-2, 759 of the 1,711 conversations that end in a tool result would have ended that way.
Our copy writes the text before the call, as the model wrote it. This was seen by rendering the templates, not by
running the model.

## Run it

Push first, then create the pod as in [gpu-walkthrough.md](gpu-walkthrough.md). On the pod, name the model for the setup:

    export FV_MODEL=google/gemma-4-E4B-it
    nohup bash scripts/gpu/setup.sh >/workspace/setup.log 2>&1 &

Smoke first, and keep the pod, because the transcripts have to be read before the pilot is worth running:

    FV_REMOTE=gdrive:efv/smoke-gemma-1 FV_AFTER=keep bash scripts/gpu/run.sh \
      bash scripts/serve_and_smoke.sh smoke 10 gemma

`keep` leaves the pod billing. Besides the PASS lines, look for these in the smoke log and the transcripts:

- **Tool calls are real calls.** No `<|tool_call>`, `call:` or `<|channel>` in any reply's text.
- **Thinking is really off.** `thinking 0` in the ledger line, and no reply that is empty but cost many tokens.
- **No agent says that a tool is missing.** On the first Qwen smoke this hurt only the team candidates.
- **P(True)** is there for at least half of step 1 (the smoke checks this).

Then the pilot:

    FV_REMOTE=gdrive:efv/pilot-gemma-1 FV_AFTER=delete bash scripts/gpu/run.sh \
      bash scripts/serve_and_smoke.sh pilot gemma

Reports: `results/pilot_gemma/{workbench,musique}.report.json`. The 9B's pilot took 22 minutes on the same GPU. Gemma's
speed is not known.

## After it

The replication gets its own pre-registration before any evaluation query is run: the H1 rule unchanged, and
[H1 with templates held out](h1-new-templates.md) as a secondary analysis.
