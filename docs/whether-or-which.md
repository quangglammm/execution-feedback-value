# Does step 1 say whether the agent will fail, or which team would fix it?

Status: **written on 2026-12-24 and run on the frozen H1 records on 2026-12-25 (see Results below).** Exploratory:
H1's result was known, and [the 2026-12-22 assessment](assessment-2026-12-22.md) had already seen the pattern on MuSiQue.
It explains H1; it does not change H1's verdict. No new model runs.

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

## Results (2026-12-25)

Run on the frozen H1 branch-arm records (`results/whether_which_{workbench,musique}{,_router,_sentence}.json`).
Real spread between queries: WorkBench *whether* `36.8 pts`, *which* `15.0 pts` (lower bound `13.6`);
MuSiQue *whether* `37.7 pts`, *which* `12.6 pts` (lower bound `11.6`).

### Primary (`predictor=ridge`, `embedder=hashing`)

| Benchmark | Row | *whether* (90% CI) | *which* (90% CI) | *whether* − *which* (90% CI) | AUC | Reading (`full`) |
|---|---|---:|---:|---:|---:|---|
| **WorkBench** | query alone | `+24.0% [+14.4, +33.2]` | `+18.1% [+13.2, +22.7]` | — | `0.710` | |
| *(530 queries, 69 groups)* | **`+ full`** | **`+12.6% [+7.5, +18.2]`** | **`-0.0% [-3.2, +2.8]`** | **`+12.7% [+7.2, +18.4]`** | **`0.757`** | **`whether, not which`** |
| | `+ no_obs` | `+7.0% [+2.3, +11.7]` | `+0.5% [-1.8, +2.6]` | `+6.5% [+1.6, +11.5]` | `0.741` | |
| | `+ uncertainty` | `+7.3% [+2.8, +11.7]` | `-0.6% [-1.6, +0.4]` | `+7.9% [+3.2, +12.4]` | `0.742` | |
| | `+ query_plus_flags` | `+6.7% [+2.1, +11.5]` | `+1.0% [-0.6, +2.4]` | `+5.8% [+0.6, +11.0]` | `0.738` | |
| **MuSiQue** | query alone | `+11.3% [+6.2, +15.9]` | `+1.5% [+0.0, +3.0]` | — | `0.654` | |
| *(850 queries, 339 groups)* | **`+ full`** | **`+1.5% [-0.8, +3.7]`** | **`-1.2% [-2.0, -0.4]`** | **`+2.7% [+0.1, +5.1]`** | **`0.657`** | **`neither is clearly predicted`** |
| | `+ no_obs` | `-1.2% [-3.0, +0.4]` | `-0.8% [-1.5, -0.1]` | `-0.4% [-2.4, +1.5]` | `0.638` | |
| | `+ uncertainty` | `+0.4% [-0.9, +1.8]` | `-0.4% [-1.0, +0.1]` | `+0.9% [-0.5, +2.2]` | `0.654` | |
| | `+ query_plus_flags` | `+0.0% [-0.0, +0.0]` | `+0.0% [-0.0, +0.0]` | `+0.0% [-0.0, +0.0]` | `0.654` | |

### Side variants (`+ full` row)

| Variant | WorkBench *whether* / *which* (Reading) | MuSiQue *whether* / *which* (Reading) |
|---|---|---|
| `--predictor router` (`hashing`) | `+12.2% [+6.9, +18.1]` / `-3.3% [-7.6, +0.6]` (**`whether, not which`**) | `-2.0% [-5.5, +1.2]` / `-25.3% [-30.2, -21.4]` (**`neither is clearly predicted`**) |
| `--embedder sentence` (`ridge`) | `+17.0% [+10.3, +23.7]` / `+1.3% [-1.3, +3.8]` (**`whether, not which`**) | `-0.0% [-2.5, +2.3]` / `-0.3% [-0.9, +0.5]` (**`neither is clearly predicted`**) |

### Takeaway

Per the pre-specified rule above, we **do not** claim *"whether, not which"* holds in general across both benchmarks:

- **WorkBench** cleanly gives **`whether, not which`** across all three variants (step 1 adds `12.2%–17.0%` of real
  *whether* variance, lifting success AUC from `0.710 → 0.757` / `0.684 → 0.761`, while *which* stays near zero with
  upper 90% bound `+2.8%` to `+3.8%`).
- **MuSiQue** gives **`neither is clearly predicted`** across all three variants: observable step-1 features add no
  clear out-of-fold lift to *whether* beyond the query (`+1.5% [-0.8, +3.7]` in primary, `-0.0%` with sentence
  embeddings) and actively hurt *which* (`-1.2% [-2.0, -0.4]` in ridge; `-25.3% [-30.2, -21.4]` in H1's logistic router).
  Earlier MuSiQue difficulty shifts (`assessment-2026-12-22.md`) were driven largely by oracle `step1_gold_hits`, which
  is not observable at runtime.
