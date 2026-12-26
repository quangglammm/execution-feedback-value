# LLM Router Assessment (2026-12-26)

Results of the check fixed in [llm-router.md](llm-router.md): does step 1 help routing when a language model reads it,
instead of a classifier on hashed words? Run once, on commit `5f55f52`, prompt hash `c99d35bd801ffb38`.

**Conclusion: a null, with both readers.** On MuSiQue, which decides, a trained router gains nothing when its reader (Qwen3.5-4B,
or Qwen3.5-9B) also sees step 1: -0.4 points with each, `null_bound`. WorkBench shows no gain either. H1's verdict stands,
and the objection "your routers only count words" now has an answer for this kind of reader. No further run is needed on this
question.

The check is post hoc and exploratory, and it is the fifth analysis of the same records.

---

## 1. Main result

Points, 90% intervals from the bootstrap over groups. B* is H1's own: 28.3k tokens on MuSiQue, 91.9k on WorkBench.

| Benchmark, reader | Without step 1 (tokens) | With step 1 (tokens) | Fallback | Delta_info | Verdict |
|---|---|---|---|---|---|
| **MuSiQue, 4B (decides)** | 44.5% (27.3k) | 44.1% (27.3k) | 4 / 6% | **-0.4 [-0.7, -0.1]** | `null_bound` |
| MuSiQue, 9B | 44.3% (27.4k) | 43.9% (27.3k) | 4 / 8% | -0.4 [-0.7, -0.1] | `null_bound` |
| WorkBench, 4B | 57.0% (88.5k) | 57.0% (88.1k) | 0 / 0% | -0.0 [-0.4, +0.4] | inconclusive |
| WorkBench, 9B | 57.5% (88.6k) | 57.5% (87.9k) | 0 / 0% | -0.0 [-0.4, +0.3] | inconclusive |

- **WorkBench is inconclusive only because it has no control here,** as fixed before the run. Its intervals are well inside +-3 points.
- **The routers did route.** Fallback is at most 8%, so the reading "it mostly fell back" does not apply.
- **The small loss on MuSiQue is not evidence that step 1 misleads.** With step-1 information taken from random other queries, the
  mean is about the same: -0.4 for the 4B and -0.2 for the 9B. It looks like the cost of noisy inputs.

## 2. Can the null be trusted?

Both controls passed, on MuSiQue.

| Control worlds | Step 1 is worth | 4B: supported (mean gain) | 9B: supported (mean gain) | Rule |
|---|---|---|---|---|
| planted | 6.9 | 20 of 20 (+2.0) | 20 of 20 (+5.0) | at least 16 |
| null | nothing | **11 of 100** (+0.0) | 5 of 100 (-0.1) | at most 12 |
| planted, power only | 4.7 | 100 of 100 (+1.2) | 100 of 100 (+3.1) | none |
| planted, power only | 3.2 | 89 of 100 (+0.7) | 100 of 100 (+1.8) | none |

- **The 4B's pass is narrow.** The limit was raised from 8 to 12 before any model call, for reasons recorded in the rules. With the old
  limit the 4B would have failed. A high false-alarm rate makes false *gains* likelier, not false nulls, so it does not weaken
  this null. It should still be reported.
- **The 4B turns only 21-29% of a planted signal into accuracy; the 9B 57-72%.** So the intervals bound what *these routers
  gain*, not what step 1 is worth. The 9B is the stronger evidence of the two, although the 4B decides by rule.
- **The planted signal is easy:** one fixed error message. Detecting it does not show that either model would detect a
  subtle sign that a team is about to fail.

## 3. What the language model added

Little, even without step 1. This matters for how strongly the result can be put.

| Router, minus the simpler choice | MuSiQue, 4B | MuSiQue, 9B | WorkBench, 4B | WorkBench, 9B |
|---|---|---|---|---|
| Without step 1, minus H1's pi_OL | +0.2 [+0.0, +0.4] | +0.0 [-0.2, +0.3] | +0.0 [-0.4, +0.4] | +0.5 [+0.2, +0.8] |
| With step 1, minus H1's pi_OL | -0.2 [-0.5, +0.1] | -0.4 [-0.7, -0.1] | -0.0 [-0.4, +0.4] | +0.5 [+0.1, +0.8] |
| With step 1, minus the best fixed within B* | +0.8 [-0.8, +2.6] | +0.6 [-1.1, +2.5] | +5.1 [+3.1, +7.2] | +5.6 [+3.5, +7.8] |
| With step 1, minus the best fixed at any price | -1.6 [-2.9, -0.3] | -1.8 [-3.2, -0.5] | +1.9 [+0.1, +3.6] | +2.4 [+0.6, +4.1] |

- **On MuSiQue, no router here captures the headroom.** Perfect routing is worth +4.4 points over `random_dag`, yet these routers
  stay below `random_dag`, which costs more than B* allows, and are not clearly above `sc`. The null therefore says that step 1 did not
  rescue routing there. It does not say that a good router had nothing to gain from step 1.
- **The two routers pick the same candidate for 80-83% of the queries.** Both also use the hashed words of the query, and the model's eight
  scores change few decisions.
- **The 4B is a poor judge of teams.** Its highest score always goes to option 1 (`alone`) or 4 (`verifier`). On MuSiQue, seeing step 1 moves
  it from 4% to 36% `verifier`. The 9B also uses other options, more so on MuSiQue. Step 1 changes what the models say, but not to better choices.

## 4. Evidence pointing the other way

All of it is on WorkBench, and none of it changes a verdict.

**Shuffle test.** The real step 1 against 199 copies taken from other queries:

| | MuSiQue, 4B | MuSiQue, 9B | WorkBench, 4B | WorkBench, 9B |
|---|---|---|---|---|
| Real gain | -0.4 | -0.4 | -0.0 | -0.0 |
| Mean of the copies | -0.4 | -0.2 | -0.2 | -0.6 |
| p | 0.545 | 0.900 | 0.255 | **0.005** |

For the 9B on WorkBench, the real step 1 beat every copy. So its scores do carry some information about step 1, but only enough to
avoid a loss, not to gain. The held-out-template check leaned the same way (p = 0.105 and 0.065).

**Routers without training.** Skill is accuracy beyond what the same mix of candidates would give at random:

| Change with step 1 | Accuracy | Skill |
|---|---|---|
| WorkBench, 4B, first choice | +1.5 [+0.1, +3.0] | **+1.4 [+0.1, +2.9]** |
| WorkBench, 4B, write first | +2.1 [+0.5, +3.8] | **+1.9 [+0.3, +3.5]** |
| WorkBench, 9B, first choice | +0.6 [-1.3, +2.7] | +0.6 [-1.4, +2.6] |
| MuSiQue, 4B, first choice | -0.8 [-1.9, +0.1] | +0.5 [-0.3, +1.3] |
| MuSiQue, 4B, write first | -1.7 [-2.6, -0.8] | **-1.0 [-1.8, -0.3]** |
| MuSiQue, 9B, first choice | -1.8 [-3.0, -0.5] | -0.5 [-1.6, +0.5] |

- Two of six skill intervals are above 0 and one is below. The two gains share a model and queries, so they are not two
  independent findings, and nothing here is corrected for the number of comparisons.
- These WorkBench routers reach 43-44%, against 57% for the trained ones. A practitioner would not choose them.
- **Possible explanation, not tested:** step 1 mostly reveals the task template on WorkBench ([whether-or-which.md](whether-or-which.md)).
  A trained router already learns that from the query; an untrained one cannot.

## 5. What the paper can say

| Supported | Not supported |
|---|---|
| We found no gain from step 1 for a trained router whose reader is a 4B or a 9B language model | Language models cannot use step 1 |
| On MuSiQue this is `null_bound`, with a control of its own | H1's own MuSiQue result is now `null_bound`. This control tested the LLM router only; H1's stays inconclusive |
| On WorkBench the intervals lie inside +-3 points, without a control | WorkBench is `null_bound` for the LLM router |
| The readers were a 4B and a 9B; the agents were the 4B | The null was replicated on a second agent model. The 9B ran no agents |
| Untrained, the 4B did slightly better with step 1 on WorkBench, far below the trained routers | Every way of reading step 1 gave a null |

Report beside it: post hoc, on records already analysed; the change of the false-alarm limit and the 4B's 11 of 100; the two
prompt-stage changes, both made on dev queries without looking at accuracy.

## 6. Remaining risks and recommendation

| Likely objection | Answer | Strength |
|---|---|---|
| The routers only count words | Two language models as readers, same null | Good |
| The reader is too small | The 9B finds planted signals reliably and still gains nothing | Fair: larger and reasoning models untested |
| One output token leaves no room to think | "Write first" was tried | Weak: 4B only, untrained, and mixed across benchmarks |
| Step 1 is too early | None | Open: name it as a limit |
| One agent model | None | Open: name it as a limit |

**Recommendation: stop here and write.** A larger reader, a new prompt or a trained "write first" router would be a sixth look at the
same records, chosen after seeing the results. A later decision point is the more informative question, but it needs new episodes and belongs
in follow-up work.

Before submission:

1. Back up `results/llm_router_4b` and `results/llm_router_9b`. Git ignores them.
2. Point the status line of [llm-router.md](llm-router.md) here, because it still reads as if nothing had been run.

Files: `results/llm_router_{4b,9b}/{control,musique,workbench}.json`.
