# Does step 1 help when a language model reads it? Rules for the LLM router

Status: **rules fixed on 2026-12-25, before any code was written or any model called.** Only the wording of the prompt may still
change, on dev queries, as said below. The config and the hash of the final prompt are committed before any evaluation
query is sent to a model. Post hoc and exploratory: H1's result is known and the same records are used. It cannot change H1's verdict.

## Question

H1's routers turn text into counts of hashed words or sentence embeddings. A reviewer will ask whether step 1 would help
a router that can read. So Qwen3.5-4B, the model that runs the agents, reads the query, or the query and step 1, and
says which candidate should finish the task. The difference between the two is Delta_info again.

No episode is run again: all eight candidates have already been run from every step 1.

## What was known when this was written

- H1: Delta_info is -0.4 points on WorkBench (`null_bound`) and -1.2 on MuSiQue. H3, held-out templates and
  whether-or-which found no stable routing signal either. **So we expect a null.** This is the fifth analysis of the same
  records, which is one more reason to call a gain exploratory.
- Perfect routing adds +1.7 points (90% CI +0.2 to +3.1) to the best fixed candidate on WorkBench, and +4.4 (+2.9 to +5.9)
  on MuSiQue. **So MuSiQue decides here,** unlike in H1: there is something to find. WorkBench is reported beside it.

## The two routers

| | Without step 1 | With step 1 |
|---|---|---|
| The model reads | the task and the eight options | the same, and the first tool call with its result |
| It gives | one score per option | one score per option |
| The router learns from | hashed words of the query + 8 scores | hashed words of the query + 8 scores |

Both have the same number of features and differ only in what the model had read. H1's hashed words of step 1 are left
out, because H3 showed that they cost accuracy on MuSiQue.

**Scores.** One call at temperature 0 with no penalties, one output token, and its 20 most likely tokens (vLLM's default limit).

1. An option's probability is the sum over returned tokens that equal its number once spaces are removed.
2. A number that is not among the 20 gets the lowest probability returned. If none of the eight is there, all get the same
   score, and we report how often this happened.
3. The eight are renormalised to sum to 1. The score is the log, floored at -10 and divided by 10, so it lies between -1 and
   0. The learners do not standardise their inputs, and the hashed words are on a similar scale.

**Why train on the scores, and not just take the model's choice?** A small model may favour a number or a kind of team
whatever the task. Training corrects a constant preference, though not one that changes with step 1. The untrained choice
is reported too.

**Everything else is H1's:** logistic regression, ridge for cost, 5 outer and 3 inner folds, 10 splits, the fallback, and
the bootstrap over groups (2,000 draws).

## The prompt

System message, the same for both routers (WorkBench puts the date line that its agents saw in front, copied into the config):

    You assign work to AI agents. All roles use the same model. One agent has already taken the first step of
    the task below; the step itself may or may not be shown to you. Every option continues from that first
    step, and every role can see it. Every role can look things up; only whoever finishes the task can change
    anything. Choose who should finish the task. Judge only how likely each option is to give a correct
    result, not its speed or cost.
    1. The agent continues and finishes the task directly, with no other agents.
    2. Three copies of the agent continue separately, and the most common result is kept.
    3. A planner writes a plan for the remaining work, and the agent carries it out.
    4. A verifier checks the work so far, then checks again after the agent's attempt; if it rejects either,
       the agent fixes it.
    5. A critic reviews the work so far, and the agent uses that review to finish the task.
    6. A manager splits the remaining work among up to three specialists, and a separate agent combines their
       reports and finishes the task.
    7. Two debaters propose how to finish and critique each other's proposals, and a judge decides and
       finishes the task.
    8. A specialist reports on the task, two critics independently review that report, and the agent uses
       their reviews to finish the task.

User message. Only the router with step 1 gets the middle part:

    Task:
    {query}

    First step:
    Tool call: {tool name}({arguments})
    Tool result: {result}

    Which option is most likely to complete this task correctly? Answer with a single digit
    from 1 to 8 and nothing else.

In "write first, then choose" (below), the last line is instead:

    Which option is most likely to complete this task correctly? Explain in at most three sentences. Then,
    on its own final line, write only "Answer: <number>", with a number from 1 to 8.

- The options say what each candidate does. They say nothing about its accuracy or cost.
- They are numbered, because the model could start a sentence with "A planner" and seem to have picked option A.
- If the agent wrote something before its tool call, it is shown above the call. The result is what the agent itself saw.
- The order is fixed, so a preference for a number is the same for every query and training can remove it.

**Tried on dev queries only** (100 MuSiQue, 60 WorkBench, step 1 from the 4B pilot), without looking at accuracy. Here the
model may write five tokens, to see whether it stops after the number. The prompt is ready when, on each benchmark:

- at least 95% of the replies are a number from 1 to 8 and nothing else;
- all eight numbers are among the 20 most likely tokens in at least 90% of the calls;
- at least 95% of the "write first" replies end in a valid answer line.

The wording may be changed at most twice. If it still fails, we stop and decide again.

**First change, 2026-12-25,** after 640 dev calls with the first wording (hash `76cb68a031d82294`) and without looking at accuracy.
It failed two checks: 7 or 8 was missing from the likely tokens in 15.8% of the WorkBench calls, and "write first" ended in a valid
answer line in only 64.5% (MuSiQue) and 50.8% (WorkBench) of the replies, always because the answer was not on a line of its own.

- Both questions now ask for their format more strictly.
- The system message now ends with "Judge only how likely each option is to give a correct result, not its speed or cost."
  This changes what the model weighs, not only the format, and we added it after seeing its choices and explanations. Without
  step 1 its one-token answer was option 1 for every dev query, and 137 of its 160 explanations spoke of overhead,
  efficiency, cost or delay, although the question is about correctness. A null would then only have shown that it prefers cheap options.

**A change in how written answers are read, 2026-12-25,** after 640 dev calls with the second wording (hash `c99d35bd801ffb38`),
again without looking at accuracy and before any evaluation query was sent. That wording passed every check except the last:
85.0% (MuSiQue) and 89.2% (WorkBench) of the "write first" replies ended in a valid answer line. The other 43 also ended
in "Answer: <number>", but straight after the last sentence. Counting them as `alone` would misread a clear answer, so an
"Answer: <number>" that ends the reply now counts there too. All 640 written replies of the two rounds can then be read, and
the second wording is kept. This changes a rule, not the wording, and does not touch the one-token scores, which decide.

The sentence about speed and cost worked only in part. Explanations that spoke of overhead, efficiency, cost or delay went from
215 to 186 of 320, and stayed at 79 of 100 on MuSiQue without step 1.

## Tokens

- Each router pays for its own call, input and output, on top of the episode. The call goes through the `Ledger`.
- The allowance is H1's own B* for each fold, not a new one. Both routers are tuned to 0.97 B*, because both pay for a
  call. The router with step 1 has the longer prompt, and so a little less left for the episode.
- A fold that falls back to a fixed candidate still pays for the call, as in H3.
- Realised spend is reported for both, and what one spent beyond the other.
- A one-token reply always counts as cut off in the `Ledger`. That is the answer's size, so no truncation check applies to it.

## Control, before the real analysis

MuSiQue never had a positive control, so a null there could not count as one. This gives it one for the LLM router.

1. In a random half of the 850 queries, the result of step 1 is replaced by H1's error message ("Error: the service timed
   out. Please retry the same call."), and the model scores these 425 again.
2. Outcomes are planted as in H1's control: after an error every candidate but the best fixed one loses a share of its
   successes; without an error the best fixed one does. Only step 1 tells which case it is.
3. In the null worlds the outcomes are the same, but what step 1 added to the scores comes from a random other query. A least
   squares fit predicts the eight scores with step 1 from the eight without it. Each query keeps its own prediction
   and gets the remainder of the other query. Its scores then vary as much as real ones and say nothing about its step 1.

| Worlds | Share lost | Knowing the error is worth | Pass rule |
|---|---|---|---|
| 20 planted | 0.35 | 6.9 points (H1's control: 7.3) | at least 16 "supported" |
| 100 null | 0.35 | nothing | at most 12 "supported" (first 8, see below) |
| 100 planted, for power only | 0.25 | 4.6 points | none, reported |
| 100 planted, for power only | 0.18 | 3.0 points | none, reported |

"Supported" here is H1's rule alone, without the shuffle test below, and B* is H1's own, not set again on the planted outcomes.
The 425 calls go to a file of their own, so that they cannot mix with the real scores.

**The limit on false alarms was raised from 8 to 12 on 2026-12-25,** after the code was written and before any model call. The
finished control was run at full size with invented scores: 7 of 100 null worlds were "supported", with a mean gain of -0.1
points. H1's simulation also had 7 in 100. H1's interval is a little too narrow, so the rate is nearer 7% than the intended
5%, and at 7% a sound control would have broken the old limit 27% of the time. It breaks the new one 2% of the time, and a
control with a rate of 20% still fails 97% of the time. The verdict on the real outcomes is protected by the shuffle test.

The control uses evaluation records, because no others have all eight candidates on MuSiQue. It prints only these
counts, never the result on the real outcomes. **If it fails, the real analysis is not run** until we have decided what to do,
and the paper reports the failure.

## Reading, fixed before the run

From MuSiQue with the trained routers. The rule is H1's, and a gain must also pass the shuffle test used for
[held-out templates](h1-new-templates.md): it must be among the 10 largest of 200, against 199 null copies made as in point 3
above, but with the real outcomes. We report the mean gain of the null copies and how much their scores vary next to the real ones.

| Verdict | Reading |
|---|---|
| supported: lower bound above 0, within B*, shuffle test passed | Step 1 helps when a language model reads it, so H1's null is about routers that count words. The paper then no longer says that we found no routing gain from step 1. It calls the gain exploratory, and "practically meaningful" only from 3 points |
| supported, but the router with step 1 is not clearly above a simpler choice | As above, and we say in the same sentence which simpler choice does as well |
| supported, but the router with step 1 fell back in more than half of the folds | As above, and we say so next to it: the gain may come from the other router doing badly |
| null_bound: 90% CI inside +-3 points, control passed | We found no gain for a router that reads step 1 with this model either. We add how often the control found 3.0 and 4.6 points |
| null_bound, but the router with step 1 fell back in more than half of the folds | It mostly did not route. We say that, and not that step 1 is uninformative |
| inconclusive: anything else, **also a gain that fails the shuffle test,** which never counts as null_bound | Not settled. The paper names LLM routers as an open limit |

The simpler choices are H1's pi_OL (44.3% on MuSiQue), the best fixed candidate that fits in B* (`sc`, 43.2% at 21.6k tokens)
and the best fixed candidate at any price (`random_dag`, 45.6% at 34.7k, against a B* of about 28.3k). "Not clearly above" means
that the one-sided 95% lower bound of the difference is not above 0.

In no case do we write that a language model cannot use step 1: this is one 4B model with one prompt.

## Reported beside it, without changing the reading

- **WorkBench**, the same analysis. It has no control here and little room for a gain, so it cannot end as null_bound.
- **The model's first choice, without training:** the number with the highest score, from the same calls.
- **Write first, then choose:** the model explains in up to three sentences and then answers, with no training. This is closest to
  how people build such routers. One reply per query at temperature 0, with no presence penalty, because a penalty would
  count against repeating the option it has just argued for. `max_tokens` is 256, as a guard. What counts is an
  "Answer: <number>" that ends the reply, or else the last line of that form. A reply without either counts as `alone`, and we report how many there were.
- For the two untrained routers above, B* is not enforced, so step 1 could seem to help only by moving the model towards teams that
  are better on average. We therefore also report **skill**: accuracy minus what the same mix of candidates would give if
  dealt out to queries at random. A gain in accuracy without a gain in skill does not count as using step 1. Its interval comes from the
  same bootstrap over groups, with the mix and each candidate's mean worked out again in every draw.
- **Qwen3.5-9B as the reader,** one-token scores only, with its own 425 control calls and the same pass rule. It runs no agents. Its
  tokens count one to one against the same B*, which favours it: this makes a null stronger, and a gain has to be
  reported with that caveat. If it fails the dev checks with the final prompt, or its control, it is left out and we say so.
- Every router against the three simpler choices above, with tokens.
- How often each candidate is picked, and how often step 1 changes the pick.

## Limits

- The control plants one plain error message. Real signals are harder to read.
- One output token leaves no room to reason. "Write first" covers this, but untrained.
- The 4B model judges teams made of itself. The 9B may judge better, but its tokens cost more to compute.

## Cost and code

| Calls | 4B | 9B |
|---|---|---|
| Scores, 1,380 queries, with and without step 1 | 2,760 of one token | 2,760 of one token |
| Control | 425 of one token | 425 of one token |
| Write first, then choose | 2,760 short ones | none |
| Dev queries | 640 per round, at most three rounds | 320, once, with the final prompt |

H1 made about 721,000 calls, so all of this is under 2% of them, on the same server setup (vLLM 0.35.0, FP8, thinking off).

New code goes in `feedback_value/llm_router/` with its own record type. `runtime/`, `analysis/`, `h1/` and `records.py` are
not touched, so H1's freeze check must still pass. Tests run offline: a `FakeLLM` that reads the error must be
found, and one that ignores step 1 must not.

Order: commit these rules; build and test; dev queries; commit the final prompt; scores; control; real analysis, once.

## Run it

From the Mac. The script uploads the saved first steps, rents the pod, installs everything and starts the calls. Dev
queries first; the pod stops itself afterwards:

    bash scripts/gpu/launch_llm_router.sh dev --dry-run     # checks only, no pod is created
    bash scripts/gpu/launch_llm_router.sh dev

When the checks pass, put the printed hash into both `configs/llm_router_*.yaml`, commit and push. Then the 4B's
evaluation queries, the 9B's dev check and, if it passes, the 9B's evaluation queries (`eval` refuses to start before
that commit). The pod deletes itself once the results are uploaded:

    bash scripts/gpu/launch_llm_router.sh eval --pod ID     # without --pod: on a new pod

The script prints the commands that follow the run and fetch the results into `results/llm_router_*`.

On the Mac, for `4b` and then `9b`, the control before the analysis:

    d=results/llm_router_4b
    runs() { echo "--step1 results/h1-$1-1/h1/$1.step1.jsonl --episodes results/h1-$1-1/h1/$1.episodes.jsonl --reads $d/$1.jsonl"; }
    uv run python -m feedback_value.llm_router.control $(runs musique) --control-reads $d/control_musique.jsonl --out $d/control.json
    uv run python -m feedback_value.llm_router.analyze $(runs musique) --control $d/control.json --out $d/musique.json
    uv run python -m feedback_value.llm_router.analyze $(runs workbench) --control $d/control.json --out $d/workbench.json

## Decided on 2026-12-25

1. **MuSiQue decides, not WorkBench.** This departs from H1, because WorkBench leaves little to find. The paper says so.
2. **"Write first, then choose" is kept,** for the objection that one token leaves no room to think.
3. **Qwen3.5-9B is added as a second reader,** for the objection that a 4B model is too weak to judge. No agents are run with it, so
   this does not reopen the replication.

Two rules were checked offline on MuSiQue, with invented scores and planted outcomes, before any model call. Dividing the
scores by 10 changed nothing, while probabilities instead of logs lost part of the planted gain (+2.4 points against
+3.8). An earlier null world, which added the change from another query, had scores that varied twice as much as real
ones; the fit in point 3 matched them.
