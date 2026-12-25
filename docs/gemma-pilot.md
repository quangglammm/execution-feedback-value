# Smoke test and pilot for the replication model, Gemma 4 E4B

Status: **first smoke test failed on 2026-12-25 (below); the fixes have not been run yet.** This comes before the
replication's pre-registration. It uses dev queries only and says nothing about H1.

## What it decides

[PLAN.md](PLAN.md) chose Gemma 4 E4B on 2026-12-20, before any run of it, with Ministral 3 8B as the fallback "if E4B
cannot be served or pilots outside 40-60%". Fixed before the first run, except the second row:

| Result | What we do |
|---|---|
| Smoke fails | Fix the serving and run it again. If it cannot be served at FP8 on the L40S: Ministral 3 8B |
| Smoke fails only on copied answers, at most 5% of them | Read them, then run the pilot (added after the first smoke test) |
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
| Chat template | `configs/gemma4_chat_template.jinja` | Google's own, with two changes (below) |
| Images, audio, video | off | We send text only |

**Template change 1: text before the tool call.** When a reply has both text and a tool call, Google's template and
vLLM's write the text *after* the tool result, close the turn, and do not open a new one. The model would then be
asked to go on from a finished turn. In the 4B's transcripts of commit-check dev-2, 759 of the 1,711 conversations
that end in a tool result would have ended that way. Our copy writes the text before the call, as the model wrote it.
This was seen by rendering the templates, not by running the model.

**Template change 2: an empty thought block.** With thinking off, Gemma still thought in some calls of the first smoke
test. vLLM's template puts an empty thought block at the start of the model's turn; Google's does not. We add it there
and also after a tool result, where neither template has it, because roughly half of the thinking seemed to start there
(estimated from token counts). Whether it works is for the next smoke test to show.

## The first smoke test (2026-12-25)

`gdrive:efv/smoke-gemma-1`, commit `259efd9`, 10 queries per benchmark, 10 minutes. WorkBench passed every check it had
then; MuSiQue failed one.

- **Tool calls worked:** no special tokens in the text, no failed calls, no calls cut off.
- **Thinking was not off:** 12% of the output on WorkBench and 20% on MuSiQue, in 30 and 52 of 160 episodes. No check
  looked at this; now one does.
- **Copied answers failed the check:** 5 of 160 MuSiQue answers, such as an empty "The answer is" or `<answer>`. This is
  how the model writes, not how it is served, and such an answer is simply scored as wrong. Hence the added rule.
- **It often does not follow the prompt:** it asked a question instead of acting on 4 of 10 WorkBench queries, and about
  54 of 160 MuSiQue answers were "unknown" or similar. The prompts stay as they are: they are frozen, and the
  replication must use the same ones.
- **Accuracy was low:** `alone` got 3 of 18 on WorkBench and 1 of 20 on MuSiQue (the 4B on the same queries: 6 of 17 and
  5 of 20). Ten queries cannot settle it; the pilot's 40-60% rule does.

## Run it

Push first. From the Mac, smoke first, with a new results folder each time something changed:

    FV_REMOTE=gdrive:efv/smoke-gemma-2 bash scripts/gpu/launch_gemma.sh smoke            # add --pod ID to reuse a pod

The pod stays on, and billing, because the transcripts have to be read before the pilot is worth running. Besides the
PASS lines, look for these in the smoke log and the transcripts:

- **Tool calls are real calls.** No `<|tool_call>`, `call:` or `<|channel>` in any reply's text.
- **Thinking is really off** (the smoke checks this), and no reply is empty but cost many tokens.
- **No agent says that a tool is missing.** On the first Qwen smoke this hurt only the team candidates.
- **P(True)** is there for at least half of step 1 (the smoke checks this).

Then the pilot:

    bash scripts/gpu/launch_gemma.sh pilot --pod ID

Reports: `results/pilot_gemma/{workbench,musique}.report.json`. The 9B's pilot took 22 minutes on the same GPU. Gemma's
speed is not known.

## After it

The replication gets its own pre-registration before any evaluation query is run: the H1 rule unchanged, and
[H1 with templates held out](h1-new-templates.md) as a secondary analysis.
