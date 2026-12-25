# Smoke test and pilot for the replication model, Ministral 3 8B

Status: **the rules and the temperature below were fixed on 2026-12-25, before the first run. The smoke test passed and the
pilot missed the band on both benchmarks the same day (below), so by the rules Ministral is not used. The replication was then
stopped, with no third model ([PLAN.md](PLAN.md), M6).**
Gemma 4 E4B, the first choice, failed its last smoke test ([gemma-pilot.md](gemma-pilot.md)), so the fallback that
[PLAN.md](PLAN.md) named on 2026-12-20 takes its place. This comes before the replication's pre-registration. It
uses dev queries only and says nothing about H1.

## Rules, fixed before the first run

As for Gemma, except that the limit of three smoke tests is set from the start.

| Result | What we do |
|---|---|
| Smoke fails | Fix the serving and run it again, at most three smoke tests in all. A run that ends before the model answers any query, or that breaks from outside, such as a lost pod, does not count |
| Smoke fails only on copied answers, at most 5% of them | Read them, then run the pilot |
| The third smoke test fails in any other way | Ministral cannot be used. The plan names no other model: decide what to do before running anything else |
| `alone` is in 40-60% on both benchmarks | Use Ministral for both |
| In 40-60% on WorkBench only | Use Ministral for WorkBench, which decides H1. Whether to run MuSiQue is decided with the pre-registration |
| Outside 40-60% on WorkBench | Ministral cannot be used, as above |
| 0.5% or more of the calls cut off on a benchmark | Read those calls first. Repetition loops are not cured by a larger limit |

The band is applied to the point estimate. With 60 queries its 95% interval is about +-12 points, so a result near an
edge is weak evidence either way. We do not compare its accuracy with Qwen's.

## Settings

Same dev queries, candidates (alone, sc, verifier), R, prompts, turn limits and `max_tokens` as the 4B pilot. Different:

| Setting | Ministral 3 8B Instruct 2512 | Why |
|---|---|---|
| Temperature | 0.15 | See below |
| top_p, top_k, presence penalty | none | [The model card](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) gives none |
| Weights | the model's own FP8 | They are published in FP8, so vLLM does not quantize them |
| Tokenizer and chat template | Hugging Face's, not Mistral's | See below |
| Tool and reasoning parser | `mistral` for both | The Instruct model should not think. The parser is there so that the smoke test would see it |
| Images | off | We send text only |

**Temperature.** The card's text recommends "below 0.1" for production, but all its examples use 0.15, the only number
it gives. We take 0.15. Either is much lower than Qwen's 0.7, and that has a cost: the runs of one query will resemble
each other more, so self-consistency (three samples and a vote) has less to work with and may add little over `alone`.
A higher value would avoid this, but would break the plan's rule that every model runs with its card's own settings.

**Tokenizer.** [vLLM's recipe](https://recipes.vllm.ai/mistralai/Ministral-3-8B-Instruct-2512) uses Mistral's own
tokenizer code. We cannot: it accepts only letters, digits, `_` and `-` in tool names, and every WorkBench tool has a
dot (`calendar.search_events`). vLLM also refuses the `chat_template_kwargs` that our client sends with every request.
With Hugging Face's tokenizer and the chat template that comes with the model, neither is a problem.

Checked offline on 2026-12-25, on real conversations from the third Gemma smoke test (`mistral_common` 1.13.1):

- Mistral's code refused 607 of 2,033 prompts, each time because of a dot in a tool name.
- With the dots replaced, the template gave exactly the same tokens as Mistral's code on all 1,017 prompts compared.

The tool descriptions in this check were short stand-ins, not WorkBench's own. The smoke test then
ran with the real ones.

## The smoke test (2026-12-25, `smoke-ministral-1`, commit `f2ab8ca`, 10 queries per benchmark)

Every check passed on both benchmarks. `alone` is compared with Qwen3.5-4B's smoke test on the same queries, without the
episodes that had an injected error.

| | WorkBench | MuSiQue |
|---|---|---|
| Thinking, share of the output | 0% | 0% |
| Calls cut off | 1 of 1,359 | 0 of 1,876 |
| Copied answers | not checked | 0 of 160 |
| `alone` correct, Ministral / Qwen 4B | 6 of 17 / 6 of 17 | 4 of 20 / 5 of 20 |
| `sc`: all three samples took the same steps, Ministral / Qwen 4B | 14 of 20 / 11 of 20 | 6 of 20 / 2 of 20 |

From the transcripts: no special tokens in any text and no empty replies. "Unknown tool" errors are as common as with
Qwen; they come mostly from read-only helpers that try to write. Ministral sometimes shortens
`company_directory.find_email_address` to `company_directory` (13 calls, 12 of them on one query); this is the model, not
the serving. The two parts took 585 and 549 seconds, against 290 and 253 for Qwen's 4B, for about the same number of
output tokens on WorkBench and fewer on MuSiQue: the server itself is slower with this model.

## The pilot (2026-12-25, `pilot-ministral-1`, commit `4be750e`)

| | WorkBench (60 queries) | MuSiQue (100 queries) |
|---|---|---|
| `alone`, 95% interval | **36.7%** (24.8-48.5) | **29.0%** (20.5-37.5) |
| `sc` / `verifier` | 35.0% / 30.8% | 30.0% / 19.5% |
| `alone`, Qwen 4B's pilot, same queries | 55.0% | 43.0% |
| Difference, +- one standard error | -18.3 +- 6.7 points | -14.0 +- 4.7 points |
| Calls cut off | 2 of 2,392 | 0 of 8,308 |

**By the rules, Ministral cannot be used**: WorkBench decides, and 36.7% is below 40%. The interval reaches into the band,
but the rule is applied to the point estimate, as it was for the other models.

It does not look like a serving fault. Only 3 of the 76 wrong WorkBench runs of `alone` contain a tool error, and no
special tokens reached any text. On MuSiQue, `alone` used up its 12 turns in 64 of 200 runs (Qwen 4B: 12). One MuSiQue
episode of `verifier` is missing (599 of 600): the model gave an empty reply, which the chat template then refused.

**Speed.** vLLM's front end, not the GPU, set the pace: it builds the Mistral parser anew for each request, about 48 ms each
time on one CPU core, so about 4 requests ran at once where Qwen had about 60. If this model is served again, try
`--api-server-count 8` first (not tested).

## Run it

Push first. From the Mac, with a new results folder each time something changed:

    bash scripts/gpu/launch_replication.sh ministral smoke --dry-run
    bash scripts/gpu/launch_replication.sh ministral smoke            # add --pod ID to reuse a pod

The pod stays on, and billing, because the transcripts have to be read before the pilot is worth running. Besides the
PASS lines, look for these:

- **Tool calls are real calls.** No `[TOOL_CALLS]`, `[ARGS]` or `[THINK]` in any reply's text.
- **No call fails on an empty reply.** The template refuses a conversation in which the model said nothing at all.
- **No agent says that a tool is missing**, and the model acts instead of asking the user a question.
- **P(True)** is there for at least half of step 1 (the smoke checks this).
- **`sc` is not just `alone` three times.** If its three samples are nearly always the same, say so in the paper.

Then the pilot. Reports: `results/pilot_ministral/{workbench,musique}.report.json`.

    bash scripts/gpu/launch_replication.sh ministral pilot --pod ID

## After it

The replication gets its own pre-registration before any evaluation query is run: the H1 rule unchanged, and
[H1 with templates held out](h1-new-templates.md) as a secondary analysis.
