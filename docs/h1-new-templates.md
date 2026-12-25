# Does step 1 help on a new kind of task? H1 with templates held out

Status: **run on 2026-12-25 (see Results), after the reading rules were approved and committed (`d9c043a`).** Post hoc
and exploratory: it was planned after H1's result was known, it uses the same records, and it does not change H1's
verdict. No new model runs.

## Question

H1 found no gain from seeing step 1. But H1's folds keep only a query together, not its template, so a router usually
trained on other queries of the same template. The query-only router can then recognise the task and may already know
which candidate suits it. On a new kind of task it cannot, and that is where seeing step 1 has the most room to help.

## What was known when this was written

- H1: Delta_info is -0.4 points on WorkBench (`null_bound`) and -1.2 on MuSiQue.
- The [template checks of whether-or-which](whether-or-which.md) used these records with templates held out. Step 1
  did not clearly add anything about *which* candidate to pick, in any variant. **So we expect a null here.** What is
  new is the policy itself: its choices, its fallback and its budget.
- Perfect routing adds +1.7 points (90% CI +0.2 to +3.1) to the best fixed candidate on WorkBench. That number errs
  low, but it leaves little room over a fixed candidate. Delta_info here could still be larger, if the query-only
  router does worse than the best fixed candidate on new templates.

## Method

Everything is H1's own code and settings, except that a template is never in both the training and the test part. This
holds for the outer folds, for the inner folds where the routers are tuned and may fall back, and for the allowance B*.
The mean is still over queries and the bootstrap still over templates, so the result can be compared with H1's.

On MuSiQue a "template" is a group of questions that share single-hop facts. It is not a kind of task, so MuSiQue only
tests new facts. **WorkBench decides the reading;** MuSiQue is reported beside it.

## Reading, fixed before the run

From WorkBench with H1's main settings (logistic regression, hashed words). The verdict is H1's rule with one condition
added to "supported": the gain must also pass the **shuffle test**. The analysis is repeated on 199 copies of the
data in which every query gets the step 1 of a random query, and the real gain must be among the 10 largest of the 200.
The control below shows why this is needed.

| Verdict | Reading |
|---|---|
| supported: lower bound above 0, within B*, shuffle test passed | Step 1 helps on new kinds of task, and H1's null is limited to familiar ones. Because this is post hoc, the paper claims it only if the replication on a second model, where it is registered first, shows it too |
| null_bound: 90% CI inside +-3 points, control passed | We found no gain on new kinds of task either, for a router of this kind. **We add that this check misses most gains of 3 points and about a quarter of gains of 5 points** (see the simulation), and do not call it a bound as in H1 |
| null_bound, but pi_CL fell back in more than half of the folds | The router with step 1 mostly could not beat a fixed candidate, so it did not route. We say that, and not that step 1 is uninformative |
| inconclusive: anything else, also a gain that fails the shuffle test | Not settled. The paper says that H1 is shown for familiar kinds of task only |

If the verdict is "supported" while pi_CL fell back in more than half of the folds, we say that next to it. MuSiQue has
no control of its own, so as in H1 it cannot end as null_bound.

Always reported with it, without changing the reading:

- the difference between Delta_info here and in H1, with its paired interval. Only this number may be used to say that
  step 1 is worth more, or less, on new kinds of task than on familiar ones;
- each router against the best fixed candidate: does routing from the query carry over to new templates at all? The
  best fixed candidate is picked on all queries and is not capped by B*, so it is too strong an opponent;
- how often the two routers pick the same candidate, and how often each falls back;
- the same analysis with sentence embeddings, without a control.

It is run once with these settings.

## Results (2026-12-25)

**WorkBench: `null_bound`. We found no gain from step 1 on new kinds of task either, for a router of this kind.** The
router did route: pi_CL fell back in only 10% of the folds. As fixed above, this check misses most gains of 3 points and
about a quarter of gains of 5 points, so it is not a bound as in H1.

Points, 90% intervals. Files: `results/new_templates/{workbench,musique}{,_sentence}.json`.

| | WorkBench (main) | MuSiQue | WorkBench, sentence | MuSiQue, sentence |
|---|---|---|---|---|
| **Delta_info, new templates** | **-1.0 [-2.0, +0.0]** | -0.4 [-1.1, +0.2] | -0.1 [-1.0, +0.8] | -0.2 [-0.8, +0.4] |
| Step 1 shuffled, mean (p) | -1.6 (0.105) | -0.2 (0.835) | -0.8 (0.065) | -0.4 (0.215) |
| Delta_info in H1 | -0.4 [-1.2, +0.4] | -1.2 [-2.0, -0.4] | +0.5 [-0.0, +1.0] | -0.6 [-1.3, +0.2] |
| New minus familiar | -0.6 [-1.4, +0.2] | +0.7 [+0.2, +1.3] | -0.6 [-1.4, +0.2] | +0.4 [-0.1, +0.9] |
| pi_OL minus the best fixed | -0.6 [-2.4, +1.1] | -2.9 [-4.6, -1.4] | -1.9 [-3.8, -0.2] | -2.4 [-4.1, -0.9] |
| pi_CL minus the best fixed | -1.5 [-3.3, +0.2] | -3.4 [-5.2, -1.6] | -2.0 [-3.9, -0.1] | -2.6 [-4.4, -1.0] |
| Accuracy pi_OL / pi_CL | 54.5 / 53.6 | 42.7 / 42.3 | 53.2 / 53.1 | 43.2 / 43.0 |
| Fallback pi_OL / pi_CL | 6% / 10% | 32% / 58% | 12% / 12% | 28% / 34% |
| Same candidate picked | 54% | 58% | 59% | 51% |
| Verdict | null_bound | inconclusive | inconclusive | inconclusive |

pi_CL stayed within B* in all four. The last three end as inconclusive because they have no control, not because their
intervals are wide: all four are inside +-3 points.

- **Step 1 is not worth more on new kinds of task than on familiar ones.** On WorkBench the difference leans the other way
  and is not clear. On MuSiQue it is above 0, but only because step 1 does less harm there: Delta_info itself is not
  above 0, and pi_CL fell back in 58% of the folds.
- **Routing from the query does not clearly carry over either.** On new templates pi_OL is no longer above the best fixed
  candidate (WorkBench: 54.5 against 55.1; in H1 it had 57.0). That candidate is allowed to spend more than B*, though:
  `debate` 115k tokens against 93k, and on MuSiQue `random_dag` 35k against 28k.
- **On WorkBench the real step 1 did a little better than a shuffled one** (p = 0.105 and 0.065). Neither passes, so we
  claim nothing from it. It would fit a step 1 that carries a little information, worth less than what the extra features
  cost the router.

## Control

`scripts/new_templates_control.py`, on the control queries only. **The first trial failed, and two rules were changed
because of it, before any run on the H1 records.**

**1. The positive control** is H1's: a planted signal that only step 1 shows, and the same outcomes with step 1 shuffled.

| 100 control queries, 52 templates | Mean Delta_info | "Supported" | Pass rule |
|---|---|---|---|
| planted, worth 7.3 points | +5.6 | 20 of 20 | at least 16 |
| shuffled, first trial | -0.2 | **3 of 20** | at most 2 (H1's rule): **failed** |
| shuffled, 100 draws, the first 20 included | -0.5 | 7 of 100 | at most 8 (new rule): passed |

A sound 5% test gives 3 or more in 20 in 8% of cases, so 20 draws say little. The new rule uses 100 draws, and a sound
test fails it 6% of the time. Before setting it we had seen 4 false alarms in 100 other shuffles (seeds 100 to
199) of the same 100 control queries, and 3 with H1's own folds. The 80 draws that were new in the final run had 4.

**2. The simulation of H1's size,** 530 queries made from 50 control queries, 60 runs per row.
Both parts apply H1's rule alone, **without the shuffle test:**

| Planted gain | Mean Delta_info | supported | null_bound | inconclusive |
|---|---|---|---|---|
| none, step 1 shuffled | +0.2 | **9** | 51 | 0 |
| none (0.2) | +0.4 | 12 | 47 | 1 |
| 3.2 points | +1.2 | 21 | 32 | 7 |
| 4.8 points | +3.3 | 46 | 8 | 6 |

- **H1's rule alone gives too many false alarms here:** 9 of 60 with a step 1 that says nothing, where 3 are expected.
  We do not know the cause. It is not that pi_CL falls back more often: it does (by 6 points of the folds), but just as
  much in the runs without a false alarm, and the correlation with the gain is 0.03. Whatever the cause, such a gain is
  not information in step 1. Hence the shuffle test, which holds this kind of false alarm at 5% by construction.
- **The row "none (0.2)" is not a clean null.** Half of its queries keep their own real step 1, which may carry some
  signal. Its 12 against 9 is within chance.
- **The shuffle test should cost little power.** As a rough estimate, all 21 and all 46 supported runs are above the
  95th percentile of the shuffled row (+0.8 points). The real test shuffles each data set itself, and 199 shuffles
  leave some luck: a gain whose exact p is 0.03 still fails 8% of the time.
- **The check is weaker than H1.** A gain of 5 points is found about three times in four, and one of 3 points about one
  time in three (H1: always, and four times in five). A planted 3 points ends as null_bound in 32 of 60 runs.

Limits: the planted error reads the same in every template, so it carries over to new ones as well as anything can, and
real signals would be harder to find. Shuffling also breaks the link between step 1 and its template, so the test does
not rule out a gain from step-1 features that only follow the template. In the simulation both routers fell back in over
70% of the folds, so the reading "did not route" is a likely one. The simulated queries come from only 39
templates; the real run has 69.

## Run it

    uv run python scripts/new_templates_control.py --out results/new_templates/control.json

    run() {
      uv run python -m feedback_value.new_templates.analyze \
          --step1 results/h1-$1-1/h1/$1.step1.jsonl --episodes results/h1-$1-1/h1/$1.episodes.jsonl "${@:2}"
    }
    run workbench --control results/new_templates/control.json --out results/new_templates/workbench.json
    run musique --out results/new_templates/musique.json    # no --control: it was made on WorkBench queries
    run workbench --embedder sentence --out results/new_templates/workbench_sentence.json
    run musique --embedder sentence --out results/new_templates/musique_sentence.json
