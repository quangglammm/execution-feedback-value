# Smoke test and pilot for the replication model, Gemma 4 E4B

Status: **closed. All three smoke tests failed on 2026-12-25, so by the rules below Gemma is not used.** This came before
the replication's pre-registration. It used dev queries only and says nothing about H1.

## What it decides

[PLAN.md](PLAN.md) chose Gemma 4 E4B on 2026-12-20, before any run of it, with Ministral 3 8B as the fallback "if E4B
cannot be served or pilots outside 40-60%". Fixed before the first run, except the second row (added after
the first smoke test) and the third (added after the second):

| Result | What we do |
|---|---|
| Smoke fails | Fix the serving and run it again. If it cannot be served at FP8 on the L40S: Ministral 3 8B |
| Smoke fails only on copied answers, at most 5% of them | Read them, then run the pilot |
| The third smoke test fails in any other way, for example with 1% or more of the output in thinking | It was Gemma's last: count it as "cannot be served with thinking off" and pilot Ministral 3 8B. A run that ends before the model answers any query, or that breaks from outside, such as a lost pod, does not count |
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
| Thinking | off, and the token that opens a thought is blocked | Turning it off is not enough for this model (below) |
| Images, audio, video | off | We send text only |

**Template change 1: text before the tool call.** When a reply has both text and a tool call, Google's template and
vLLM's write the text *after* the tool result, close the turn, and do not open a new one. The model would then be
asked to go on from a finished turn. In the 4B's transcripts of commit-check dev-2, 759 of the 1,711 conversations
that end in a tool result would have ended that way. Our copy writes the text before the call, as the model wrote it.
This was seen by rendering the templates, not by running the model.

**Why a token is blocked.** With thinking off, Gemma still opened a thought in some calls of the first smoke test. We
pay for those tokens, but their text is in no record. `scripts/gpu/no_thinking.py`, a small vLLM plugin, makes the
opening token `<|channel>` impossible for every request. The model may then reason in plain text instead, which is at
least recorded. This is a change to how the model is served, so the paper has to state it.

## The smoke tests (2026-12-25, 10 queries per benchmark)

| | First, `smoke-gemma-1`, commit `259efd9` | Second, `smoke-gemma-2`, commit `70bde9a` | Third, `smoke-gemma-3`, commit `b200b4f` |
|---|---|---|---|
| Thinking, share of the output, WorkBench / MuSiQue | 12% / 20% | 78% / 85% | 10.8% / 9.0% |
| Copied answers, MuSiQue | 5 of 160 | 9 of 160 | 3 of 160 |
| `alone` correct, WorkBench / MuSiQue | 3 of 18 / 1 of 20 | 8 of 17 / 4 of 20 | 2 of 18 / 3 of 20 |

**First.** Tool calls worked: no special tokens in the text, no failed calls, none cut off. It failed on copied
answers, such as an empty "The answer is" or `<answer>`. This is how the model writes, not how it is served, and such
an answer is scored as wrong; hence the second row of the rules. Thinking was not checked then; now it is. The model
often did not follow the prompt: it asked a question instead of acting on 4 of 10 WorkBench queries, and about 54 of
160 MuSiQue answers were "unknown" or similar. The prompts stay as they are, because the replication must use the same
ones.

**Second.** We had added an empty thought block wherever the model starts to write, as vLLM's template does at the
start of a turn. That was a mistake: the model wrote its thoughts right after the block. The model card says that E2B
and E4B do not use this block. It is removed again. Accuracy was higher because the model was thinking. We do not
switch to thinking on for that reason: H1 ran with thinking off, and that would be choosing the setup by its results.

**Third.** The block on `<|channel>` worked, but the model got around it: it reasoned in plain text and then wrote the
closing token `<channel|>`. vLLM counts everything before that token as thinking and drops the text. This happened in 44
of 1,938 calls. It was seen directly in one WorkBench step 1, whose saved logprobs hold about 1,000 tokens of planning
while its recorded thought is empty; no raw text was saved for the other 43, so the same cause is assumed there.

## Outcome

By the third row of the rules, Gemma cannot be served with thinking off. It was not piloted. The replication goes on
with Ministral 3 8B: [ministral-pilot.md](ministral-pilot.md).

Blocking the closing token as well might pass the check, but it would be a fourth attempt after a limit of three, and
the model would still write the same reasoning, as visible text.
