# Does step 1 say whether the agent will fail, or which team would fix it?

Status: **analysis written on 2026-12-24, before it was run on the H1 records.** Exploratory: H1's result was known,
and [the 2026-12-22 assessment](assessment-2026-12-22.md) had already seen the pattern on MuSiQue. It explains H1; it
does not change H1's verdict. No new model runs.

## Question

H1 found that seeing step 1 does not help to pick a better candidate. There are two very different reasons why:

- step 1 says little about how the run will go; or
- step 1 says **whether** the run will go well, but the same for every candidate, so it does not say **which** to pick.

The second is the more interesting claim. Predicting failure would then not be enough to choose a team.

## Method

For each query, the accuracies of the eight candidates split into their mean (*whether*) and each candidate's
distance from that mean (*which*). Each part is predicted out of fold, from the query and from the query plus step 1.
The readout is the **share of the predictable differences that step 1 adds**:

    (squared error from the query - squared error from query + step 1) / real variance of that part

The noise from having four seeds is the same in both errors and cancels. The real variance is the covariance between
two halves of the seeds, so it leaves that noise out too. The two shares can therefore be compared.

Records, features, folds (10 splits of 5) and bootstrap groups are H1's. The predictor is a ridge regression with its
own penalty for each part, so that a weak result on *which* is not caused by the settings that suit *whether*.

## Reading, fixed before the run

From the row `full` (H1's features), 90% intervals, checked in this order for each benchmark:

| Reading | When |
|---|---|
| which, not whether | *whether* is not above 0 and *which* is. **This goes against the claim** |
| neither is clearly predicted | neither is above 0 |
| nothing to know | the candidates show no clear real differences within a query, so there was nothing for a router to find |
| unclear | *whether* is above 0, but not clearly larger than *which* |
| both, but whether more than which | *which* is above 0 too: step 1 does carry some routing information |
| **whether, not which** | *whether* is above 0 and clearly larger than *which*, and *which* is not above 0. **This is the claim** |

"Above 0" means that the lower end of the interval is above 0. We make the claim in general only if both benchmarks
give the last reading. Even then "not which" means "not found": we report the upper end of the interval with it.

Beside it, without changing the reading: step 1 without the observation, the model's own uncertainty, the three
flags, `--predictor router` (the beliefs of H1's own router) and `--embedder sentence`.

## Check on simulated data

20 runs each with 530 queries in groups of 10, 8 candidates and 4 seeds (2 splits and 500 bootstrap draws, for speed).
Step 1 is one clear message that moves accuracy up or down by the planted amount:

| Planted | *whether* added | *which* added | *which* above 0 |
|---|---|---|---|
| nothing | -0.3% | -0.5% | 1 of 20 |
| 10 points, the same for all candidates | +15.3% | -0.3% | 1 of 20 |
| 5 points, half the candidates up and half down | -0.3% | +11.2% | 20 of 20 |
| both | +15.4% | +10.9% | 20 of 20 |

So a routing signal of 5 points would be seen if it were this clear. Real signals are spread over more varied text.

## Run it

    for b in workbench musique; do
      uv run python -m feedback_value.whether_which.analyze \
          --step1 results/h1-$b-1/h1/$b.step1.jsonl \
          --episodes results/h1-$b-1/h1/$b.episodes.jsonl \
          --out results/whether_which_$b.json
    done
