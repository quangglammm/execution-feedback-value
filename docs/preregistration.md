# Pre-registration: H1

Status: **frozen on 2026-12-20**, by the commit that added this line, before any evaluation query was run. Later
changes are listed under Deviations.

## Question

H1: at the same token budget, a controller that sees the first executed step picks a better continuation than a
router that sees only the query. Delta_info is the difference in accuracy between the two. WorkBench decides H1.
MuSiQue is analysed the same way and reported beside it.

## What was known when this was written

- No evaluation query has been run. Pilots and smoke tests used the dev split ([pilots.md](pilots.md)).
- The positive control ran on its own 100 queries. Its first design **failed**, and both the control and the
  estimator (10 splits instead of 1) were changed after seeing that. [control.md](control.md) has the full account.
- Hashed words stay the main features. Sentence embeddings found more of the planted signal at 100 queries and the
  same amount at 530 (simulated), so there was no reason to change.
- On the 50 control queries without an injected error, Delta_info is -0.2 points (90% CI -1.4 to +0.8).

## Data

| | WorkBench | MuSiQue |
|---|---|---|
| Queries | 530 | 850 |
| Branch arm: one step 1, then 8 candidates x 4 seeds | 16,960 episodes | 27,200 episodes |
| Native arm: 8 candidates x 2 seeds from scratch | 8,480 episodes | 13,600 episodes |
| `max_tokens` (runaway guard only) | 4096 | 8192 |

Model: Qwen3.5-4B, FP8, thinking off, the model card's sampling, vLLM 0.35.0 on one L40S.

A run is used if `scripts/check_run.py` passes: every episode there once, and under 0.5% of calls cut off in each
arm. Failed episodes are run again with the same seed. No query is left out. Accuracy is not looked at before the
run check passes.

## Analysis

1. Cost is total tokens per episode: input with cached tokens, output, and the shared step 1.
2. Both policies learn success and cost per candidate. pi_OL sees the query; pi_CL sees the query and step 1
   (what the agent wrote, its tool call, the result and three flags). Features are hashed words.
3. Both get the allowance B*, which is what the query-only router spends when cost is ignored, from training folds.
   A policy that does not beat the best affordable fixed candidate in inner validation falls back to that one.
4. Choices are out of fold. Accuracy and spend per query are averaged over 10 splits.
5. The interval is a bootstrap over groups of related queries: templates on WorkBench, linked questions on MuSiQue.

It is run once, with default settings:

    uv run python -m feedback_value.h1.analyze --step1 ... --episodes ... --control results/h1/control.json

## Decision

| Verdict | When | What we will say |
|---|---|---|
| supported | one-sided 95% lower bound of Delta_info above 0, and pi_CL spent no more than B* | Looking at step 1 helps at the same budget. "Practically meaningful" only if the estimate is at least 3 points |
| null_bound | 90% CI inside +-3 points, and the positive control passed | **A router of this kind, learned from this many queries,** gains less than 3 points from step 1 |
| inconclusive | anything else | The estimate and its interval, no claim |

A null_bound is about the router, not about step 1 itself. In simulations at this sample size (WorkBench, 100 runs
per row, [control.md](control.md)), a planted gain of 3 points was found in 83 runs and wrongly ended as null_bound
in 17. A gain of 5 points was found in all 100. So with a null_bound we will add that a gain of about 5 points or
more would have been found, and we will not say that step 1 is worth less than 3 points.

## How much there was to gain

Next to the verdict, in the abstract as well as in the results, we report what perfect routing adds to the best fixed
candidate: picked on half of the seeds and scored on the other half (errs low), and picked and scored on the same
seeds (errs high). If H1 is not supported, the 90% CI of the first number says how to read it:

| 90% CI of perfect routing | Reading |
|---|---|
| upper end under 3 points | No sign of much to gain by routing between these candidates. Weak evidence, because the number errs low |
| lower end above 3 points | There was something to gain, and this router did not find it in step 1 |
| anything else | Not settled |

Also reported whatever they show, without a test: accuracy and tokens of every fixed candidate (is a cheap one as
good as the best?), the share of folds in which each router fell back to a fixed candidate, the estimate of every
split, and Delta_CL (pi_CL against a router on the native arm).

## Reported beside it, without changing the verdict

- The same analysis with sentence embeddings instead of hashed words (`--embedder sentence`, model pinned in
  `feedback_value/analysis/features.py`), and with gradient-boosted trees instead of logistic regression
  (`--learner gbdt`). Both are run without `--control`. We give their estimates and intervals, and say so if they
  disagree with the main analysis. Neither can turn a null or an inconclusive result into a supported one.
- H2 and H3, in that order, on the same runs. Their analyses are not written yet. They are registered separately,
  before their results are computed.

## Frozen items

`uv run python scripts/frozen_items.py --check docs/preregistration.md` compares these rows with the code. The full
H1 run refuses to start if one differs. Later changes are listed below, with date and reason.

| Item | Frozen value |
|---|---|
| Candidates | alone, sc, planner_executor, verifier, critic, two_level, debate, random_dag |
| Learner | logistic |
| Cross-validation | 5 outer and 3 inner folds, averaged over split seeds 0 to 9 |
| Bootstrap | 2000 draws, seed 0 |
| pi_CL tuned to | 0.97 B* |
| Margin | 3 points |
| Positive control | loss 0.25, 20 draws, at least 16 found, at most 2 false alarms |
| Candidates, prompts and runtime (`feedback_value/runtime`) | `44cfadfb6742a74b` |
| Analysis (`feedback_value/analysis`) | `e861d8fdce74e381` |
| H1 run, control and report (`feedback_value/h1`) | `a41615b1209e993e` |
| Record format (`feedback_value/records.py`) | `952f4706b4516a76` |
| Package versions (`uv.lock`) | `f72ec8911809d735` |
| WorkBench config (`configs/h1_workbench.yaml`) | `567143a7b43f611a` |
| WorkBench evaluation queries (`configs/splits/workbench_eval.json`) | `54e87f74b7ad85d6` |
| MuSiQue config (`configs/h1_musique.yaml`) | `6e5c9cafba5991bb` |
| MuSiQue evaluation queries (`configs/splits/musique_eval.json`) | `308b93f113c7073a` |
| WorkBench checkout | `49c7dfd00c03d384ec59ea57374f50b766aa5613` |
| MuSiQue index | `32d08d9ac35d6bedfc10f78102daf54e664fd113db34f28cd38782f53bc0dc19` |

## Deviations

None so far.
