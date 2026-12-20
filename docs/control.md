# The H1 positive control (2026-12-20)

The control asks whether the pipeline can see information in step 1 when there is some. **The first design failed,
because it put no usable information there. The control was then redesigned, after seeing that result, and passed.**

## First design: an injected error, as run

100 WorkBench control queries, Qwen3.5-4B, 8 candidates, R = 4, branch arm, commit `487c1df`. For a random half,
step 1's tool call was not executed and answered "Error: the service timed out. Please retry the same call." All
3,200 episodes are there, and 0.06% of calls were cut off. Records: `gdrive:efv/control-1`, `results/control-1`.

The rule was: pass if the lower bound of Delta_info is above 0. **Result: +3.2 points, lower bound -0.2: failed.**

The error is visible in step 1, but it does not change which candidate is best. `alone` repeats the identical call
in 97% of the injected episodes and carries on. Accuracy in %, +- one standard error:

| Candidate | No error | Error | Difference |
|---|---|---|---|
| alone | 38.0 | 45.5 | +7.5 +- 9.0 |
| sc | 36.0 | 47.0 | +11.0 +- 9.1 |
| planner_executor | 54.0 | 48.5 | -5.5 +- 8.8 |
| verifier | 41.0 | 37.5 | -3.5 +- 7.9 |
| critic | 51.0 | 53.0 | +2.0 +- 8.6 |
| two_level | 49.5 | 47.5 | -2.0 +- 8.2 |
| debate | 54.5 | 52.5 | -2.0 +- 8.8 |
| random_dag | 52.0 | 56.5 | +4.5 +- 8.9 |

Knowing about the error is worth at most 1.2 points, even picked and scored on the same queries. The +3.2 was
luck in how the queries fell into folds: over 12 fold seeds Delta_info averaged -0.5 points, from -4.3 to +3.3,
and none passed. Seed 0, the one the rule used, gave the highest value of the twelve.

## What changed because of it

1. **Delta_info is averaged over 10 fixed splits** (seeds 0 to 9) instead of one. On these records it is then -0.3
   points, lower bound -1.8.
2. **The control plants a signal of known size** (`feedback_value/h1/control.py`). It keeps the real records and
   changes outcomes: after an error every candidate except the best fixed one loses 25% of its successes, and
   without an error the best fixed one does. As a comparison, the same outcomes are analysed with the step-1
   records shuffled between queries, so that step 1 says nothing.

The size of the plant was set from its value alone. The pass rule (at least 16 of 20 planted draws "supported", at
most 2 of 20 shuffled ones) was written down before the first run of the new control.

## Result of the new control

| 20 draws each | Mean Delta_info | Range | "Supported" |
|---|---|---|---|
| planted, worth 7.3 points | +4.8 | +2.3 to +7.1 | 20 |
| same outcomes, step 1 shuffled | -1.2 | -5.9 to +0.9 | 0 |

**Passed.** Delta_info errs on the low side: it finds about two thirds of what is there, because the router has to
learn the rule from few queries.

    uv run python -m feedback_value.h1.control \
        --step1 results/control-1/h1/workbench_control.step1.jsonl \
        --episodes results/control-1/h1/workbench_control.episodes.jsonl --out results/h1/control.json

With sentence embeddings instead of hashed words (`--embedder sentence`) the control passes too, and finds more: +7.0
points planted (20 of 20), -0.3 shuffled (0 of 20).

## What 530 queries can and cannot show

`scripts/h1_sensitivity.py` simulates the real sample size from the 50 control queries without an error. Verdicts of
the full rule in 100 simulated runs per row:

| Planted gain | Mean Delta_info | supported | null_bound | inconclusive |
|---|---|---|---|---|
| none (0.2) | 0.0 | 7 | 93 | 0 |
| 2.1 points | +1.0 | 57 | 43 | 0 |
| 3.2 points | +1.9 | 83 | 17 | 0 |
| 4.8 points | +3.3 | 100 | 0 | 0 |

So a gain of about 5 points is found every time and one of 3 points about four times in five. **A null_bound does not
rule out 3 points:** 17 of 100 runs with a planted 3.2 points ended there. The false-alarm rate is 7 in 100, close
to the intended 5. In a smaller run (24 draws per size), 10 splits found the 3-point gain 18 times and a single
split 13 times.

The kind of text features makes no difference at this size. On the same 22 simulated runs with a 3-point plant, hashed
words and sentence embeddings both end as supported 16 times, with a mean Delta_info of +1.7 and +1.8. The advantage
of embeddings above is an advantage at 100 queries. The plant is one clear error message, though; on real step-1
results, which differ in wording, they may still differ.

## Limits

- The new control tests the analysis. It does not show that a real runtime event can change the best candidate.
  On this model the one event we tried did not.
- The planted signal is a single, clearly worded error. Information spread over several weaker cues is harder to learn.
- Perfect routing on the 50 queries without an error is worth +5.5 points over the best fixed candidate (90% CI
  +1.5 to +10.6), so there is room for a gain, but this is a rough number.
