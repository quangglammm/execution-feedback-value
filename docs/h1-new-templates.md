# H1 on new templates: does step 1 help when the kind of task is new?

Status: **written on 2026-12-25, before it was run on the H1 records.** Post hoc: chosen after the template checks in
[whether-or-which.md](whether-or-which.md). It does not replace the pre-registered H1 verdict. It says how far that
verdict reaches. No new model runs.

## Question

WorkBench's 530 evaluation queries come from 69 templates. H1's folds keep a query together but not its template, so
the query-only router has usually been trained on other queries of the same template. It may already know which team
suits that template, which leaves little for step 1 to add. On a new kind of task it cannot know, and step 1 might
then be worth more. H1 as registered does not answer that.

## Method

The same analysis, with whole templates held out: in the outer folds, and in the inner folds that tune the budget, the
token penalty and the fallback. On MuSiQue the group is the set of questions linked by a shared single-hop fact.
Policies, features, allowance B*, the 97% headroom, the 10 splits and the bootstrap over groups are H1's frozen code.

The report also repeats H1's own folds. That row must equal H1's result (-0.4 points on WorkBench, -1.2 on MuSiQue).
If it does not, the inputs are not H1's and the rest should be ignored.

## Reading, fixed before the run

Delta_info with templates held out, 90% interval:

| Reading | When | What it means for H1 |
|---|---|---|
| step 1 helps on new templates | lower end above 0, and spend within B* | **Changes H1's conclusion:** the null holds only for kinds of tasks the router has seen |
| no gain of 3 points on new templates | whole interval inside +-3 points | The null reaches new templates too, with the limit below |
| not settled | anything else | H1's null may only be claimed for templates the router has seen |

WorkBench decides; MuSiQue is read the same way beside it. `--embedder sentence` and `--learner gbdt` are reported
beside the main run and do not change the reading.

## What it can detect

Simulated: 530 queries in 69 templates, 8 candidates, 4 seeds, equal costs, 20 runs per row. Step 1 is one clear
message that moves half of the candidates up and half down. 2 splits instead of 10, for speed.

| Planted | Mean Delta_info | helps | no gain of 3 points | not settled |
|---|---|---|---|---|
| nothing | +0.5 | 1 | 5 | 14 |
| 3 points | +1.5 | 7 | 6 | 7 |
| 5 points | +3.8 | 18 | 1 | 1 |

So a clear 5-point signal is usually found, and a 3-point one usually is not. **"No gain of 3 points" does not prove
that the gain is under 3 points:** 6 of 20 runs with a planted 3 points ended there. This test is less sensitive than
H1 was, so "not settled" is a likely outcome even if step 1 adds nothing. H1's positive control was run on H1's folds,
so it does not certify a null here.

## Run it

    for b in workbench musique; do
      uv run python -m feedback_value.new_templates.analyze \
          --step1 results/h1-$b-1/h1/$b.step1.jsonl \
          --episodes results/h1-$b-1/h1/$b.episodes.jsonl \
          --out results/new_templates_$b.json
    done
