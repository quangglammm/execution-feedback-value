# Implementation plan: Paper A, "When is early execution feedback worth acting on?"

Status: **H1 (runtime and analysis) is implemented in this first version.** Everything else below
is **planned**. The research rationale is in the five
overview files (00 to 04); this file says how to build and run it.

## 1. What is settled

| Choice | Setting |
|---|---|
| One budget | Total tokens per episode: input + output, thinking included, cached prompt tokens counted in full. A branched episode includes the shared step-1 tokens. |
| `max_tokens` | Only a runaway guard, set per benchmark from pilot output lengths. Pass criterion: under 0.5% truncated calls per arm (`EpisodeRecord.truncated_calls`). |
| Matching | Within each benchmark only, never across. B* = mean tokens of the unconstrained (lambda = 0) query-only router, estimated inside training folds. Both policies get B* as their allowance, and a gain counts only if pi_CL's realised spend stays within it (spend rule). pi_CL is tuned to 0.97 B*, because spend on held-out queries misses its target by a percent or two. What pi_CL spent beyond pi_OL is always reported next to the gain. |
| Cross-benchmark plots | Cost shown normalised: tokens divided by that benchmark's single-agent mean. |
| MuSiQue retriever | Closed pool: BM25 over the question's own 20 paragraphs. Index built once and frozen, hash recorded in the pre-registration. Fixed top-k, ties broken by paragraph id. Every query to result pair cached and replayed, so two arms issuing the same search see the same paragraphs. Supporting-paragraph recall@k reported per arm (`EpisodeRecord.extra["recall_at_k"]`). Retrieved text counts as input tokens. |
| Models | **Qwen3.5-4B** FP8, thinking off, on both benchmarks: the 9B piloted at 72% on WorkBench, above the 60% limit; the 4B at 55% and 43% (`docs/pilots.md`). Replication on a second model: **stopped on 2026-12-25, no model left** (M6). The first choice, Gemma 4 E4B, could not be served with thinking off (`docs/gemma-pilot.md`); the fallback, Ministral 3 8B, piloted at 37% on WorkBench and 29% on MuSiQue, below 40% (`docs/ministral-pilot.md`). Upper regime: Qwen4-35B-A3B. |
| Sampling | The model card's own settings for the mode we run. Qwen3.5-4B, non-thinking: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5. The same for every candidate and both benchmarks. |
| Candidates | K = 8, frozen on the dev split: alone, self-consistency, planner-executor, verifier, critic, two-level team, debate, random DAG. |
| Inference | 5-fold CV grouped by query id, averaged over 10 fixed splits (since 2026-12-20, see `docs/control.md`); bootstrap over groups of related queries (B = 2000, fixed seed): the task template on WorkBench (69 templates x 10 tasks), questions linked by a shared single-hop fact on MuSiQue; one-sided alpha = 0.05. |
| Test order | H1 first. H2 and H3 afterwards in a fixed order on the same runs (no extra alpha, no extra runs). H4 is an applied audit. |

## 2. Repository layout

| Path | Role | Status |
|---|---|---|
| `feedback_value/records.py` | The contract: `Step1Record`, `EpisodeRecord`, `Tokens`, JSONL I/O. Both halves talk only through this. Edited by hand and rarely, with a `SCHEMA` bump. | done |
| `feedback_value/runtime/` | Runs agents: LLM client with token ledger, agent loop, the eight continuations, benchmark environments (`envs/`), fault injection. Knows nothing about policies. | H1 done, rest planned |
| `feedback_value/analysis/` | Reads records, never runs a model. `outcomes` (table), `features`, `policies` (learners, lambda tuning, fallback), `info_value` (CV, Delta_info, Delta_CL), `bootstrap`, `decision`, `cv`. | H1 done |
| `feedback_value/h1/` | `run.py` (runs), `control.py` (positive control), `analyze.py` (CLI over `analysis/`). | done |
| `feedback_value/h2/`, `h3/`, `h4/` | One thin `analyze.py` each, re-using `analysis/`; H4 also holds the baseline controllers (`manta.py`, `dynaflow.py`) and the single-agent curve runner. | planned |
| `configs/` | One YAML per run (benchmark, model endpoint, N, R, seeds, guards). | H1 done |
| `results/` | JSONL records and analysis JSON. Git-ignored. Append-only; analysis never edits records. | |
| `docs/` | This plan, `preregistration.md`, and the records of the pilots (`pilots.md`) and the control (`control.md`). | |
| `tests/` | Offline only: fake LLM for the runtime, synthetic runs with known answers for the analysis. | H1 done |

The rule that keeps the split clean: runtime code may import `records`; analysis code may import
`records`; neither imports the other. A new experiment needing different data adds a field to
the records (and bumps `SCHEMA`) rather than reaching across.

## 3. Milestones

Run counts come from the overview and H1 to H4 files (rev. of 2026-12-14). They are the planning
numbers, not measured.

### M0. Setup and pilot

| | |
|---|---|
| New code | Pilot config and a small `scripts/pilot_report.py` (accuracy, tokens, truncation by benchmark and arm, sigma-hat). Serving checks for the vLLM endpoint (seed determinism, token counts agree with server metrics, cached tokens reported). |
| Reused | Runtime and `h1/run.py` as they are. |
| Runs | About 60 dev queries per benchmark, single agent plus a few candidates, a few seeds: low thousands of episodes. Qwen3.5-9B first; 4B only if needed. |
| Output | Per benchmark: `max_tokens` guard; single-agent accuracy; sigma-hat of per-query Delta; the model that lands in the 40-60% band. |
| Done when | Each benchmark has a guard with under 0.5% truncated calls on the pilot; single-agent accuracy is in 40-60% (else switch to 4B, per the 60% rule); sigma-hat is at or below 0.25 on WorkBench (the power calculation in H1: SE about 1.1 points at N = 530, before the grouping of tasks by template). **Missed:** both verifier pairs are at 0.33 to 0.42 (`docs/pilots.md`). It compares pairs of candidates, not the two policies, so `scripts/h1_sensitivity.py` replaces it: it simulates the whole rule at N = 530 (`docs/control.md`); token totals agree with the server's own counters. |

### M1. H1 runs on WorkBench, plus positive control

| | |
|---|---|
| New code | Nothing beyond M0 apart from the fault-injection config for the 100-query control. |
| Reused | `h1/run.py`, `runtime/faults.py`. |
| Runs | About 17k branched episodes (530 queries x 8 candidates x R = 4, step-1 seeds as configured) and about 8.5k native (R = 2). Control: 100 other queries, a recoverable tool error in a random half, about 1,600 extra branched runs. |
| Output | `results/h1/workbench.{step1,episodes}.jsonl`, `results/h1/workbench_control.*`. |
| Done when | Every (query, candidate) cell has R seeds on the branch arm; truncation under 0.5% per arm; the control files are separate, with the error injected into a random half of the control queries. |
| Gate | The positive control passes. **Changed on 2026-12-20, after the first design failed:** the injected error did not change which candidate is best, so there was nothing to detect. The control now plants a signal of known size in those records (`docs/control.md`). It tests the analysis, not whether a runtime event can create a signal. |

### M2. MuSiQue closed pool

| | |
|---|---|
| New code | Frozen BM25 index builder (hash written to a manifest), retrieval cache (query to result), recall@k logging. The env file `runtime/envs/musique.py` already holds the tool; this milestone hardens and freezes it. |
| Reused | Everything in M1. |
| Runs | About 27k branched (up to 850 queries) and about 14k native. |
| Output | `results/h1/musique.*` and the index manifest. |
| Done when | Re-running a query on a fresh process returns byte-identical paragraphs (test); the index hash is recorded; recall@k is reported for every arm; paragraph tokens appear in the ledger. |

### M3. H1 analysis and pre-registration

| | |
|---|---|
| New code | `docs/preregistration.md` (draft) and `scripts/frozen_items.py`, which prints the frozen items and checks them against the document. `scripts/check_run.py` checks a run without showing accuracy. Done. |
| Reused | `python -m feedback_value.h1.analyze`. |
| Output | `results/h1_workbench.json`, `results/h1_musique.json`: fixed arms, oracle, pi_OL, pi_CL with spends, Delta_info with bounds, Delta_CL, control, verdict. |
| Done when | The pre-registration is committed before any evaluation query is run (the pilot and dev split may be analysed freely, to debug). WorkBench decides H1; MuSiQue is read the same way and reported beside it. The analysis is run once on the frozen data with the pre-registered seeds. |

### M4. H2 and H3 re-scoring (no new runs)

| | |
|---|---|
| H2 new code | `h2/analyze.py`: K = 2 gate via `Outcomes.select(("alone", best_team))`, best team chosen in inner CV; two gates (alone vs self-consistency; alone vs best team); contrast 2 Delta_K2 - Delta_K8 with a paired bootstrap; routed share per arm; oracle shares. |
| H3 new code | `h3/analyze.py`: three feature sets (full; without observation, via `step1_features(with_observation=False)`; uncertainty only, via `query_plus_uncertainty`), paired bootstrap of the differences. Needs the same split seeds and per-fold B* for all three, which `measure_info_value` already takes from the query-only router. MuSiQue variant: retrieved paragraphs vs BM25 scores only. |
| Reused | All of `analysis/`. |
| Runs | None for the tests. H3 boundary cells (MATH-500, 150 x R = 3; Qwen4-35B-A3B on four benchmarks, 150 x R = 3) and PlanCraft (150 x R = 3) are M6. |
| Done when | Tests run in the fixed order H1, H2, H3, and a test that H2 is skipped when H1 is not supported. Verified on synthetic data with known answers (a world where the K = 2 gate captures all the value, one where it cannot). |

**H3 soft telemetry (logged at step 1, schema 2; token logprobs and P(True) since schema 4).** The uncertainty-only selector uses `logprob_mean` and `entropy_mean` (over the generated tokens of the step-1 call, besides the P(True) call the only one that requests logprobs), `hedge_rate` (fixed lexicon in `runtime/telemetry.py`), three token-level values and `p_true` (both below). Two more signals are logged for a side analysis only (`uncertainty_features(with_probe=True)`): `verbalized_confidence` and `entity_in_context` (the agent's hop-1 entity appears verbatim in the step-1 observation; on MuSiQue the first retrieval hop; treated as missing on WorkBench, where the probe paraphrases numeric values). All are computed from step 1 only. Verbalized confidence and the hop-1 entity come from one *probe* call on a copy of the step-1 chat, after step 1; the probe is never part of s1, so branched continuations are unchanged. Because the probe is asked after the tool has answered, its two signals carry information from the environment, so the uncertainty-only selector leaves them out (decided 2026-12-20). Schema 4 also saves the step-1 call token by token (`token_logprobs`, with the top-5 alternatives), which gives the selector the sequence logprob, the lowest token logprob and the highest token entropy, and lets other estimators be computed after the runs. `p_true` comes from a second side call, one token long, that judges the step-1 action without seeing the observation. Switch for both side calls: `telemetry.probe` in the config (default true). **Cost rule:** probe tokens are stored as `probe_tokens` on the Step1Record and are not in any episode's tokens. Any policy that uses probe-derived features (`verbalized_confidence`, `hop1_entity`, `entity_in_context`) must be charged `probe_tokens` when budgets are matched, and one that uses `p_true` must be charged `p_true_tokens`; a policy using only logprobs and hedging pays nothing extra. Missing values enter `uncertainty_features` as 0 plus a missing indicator (stateless, so fold-safe).

### M5. H4 matched-compute audit

| | |
|---|---|
| New code | `h4/manta.py` (reimplementation, checked against its paper's reported numbers before use); `h4/dynaflow.py` (wrapper over released code, orchestrator swapped to our backbone where supported, else flagged as an upper bound); `h4/single_agent_curve.py`: a 16-sample pool for self-consistency at k = 1 to 16, plus a budgeted single agent at 3-4 token budgets; `h4/analyze.py` reading the curve at each controller's realised tokens. |
| Reused | Ledger and records (controllers log every watcher and orchestrator call). Candidate list and bootstrap. |
| Runs | WorkBench-full and MuSiQue, N = 300 each, R = 3: about 3.6k controller runs plus about 10k single-agent samples. |
| Output | Per controller and benchmark: unmatched gain, matched gain, bounds, tool calls per episode; the shared ladder plot (best fixed arm, pi_OL, K = 2 gate, pi_CL, controllers). Secondary: WorkBench to PlanCraft telemetry transfer, descriptive. |
| Done when | MANTA reproduces its published headline within a stated tolerance; tokens per episode logged for every controller call; per controller: supported if unmatched gain > 0 and the matched gain's upper 95% bound is below half the unmatched gain. |

### M6. Upper regime, secondary cells

**The replication of H1 on a second model was stopped on 2026-12-25, before any evaluation query was run.** Both models
named in advance failed the checks set for them, and the plan names no third. A new model would cost more and was judged
unlikely to change the conclusion. The paper must therefore say that H1 rests on one model, Qwen3.5-4B, and that Gemma 4 E4B
and Ministral 3 8B were tried and ruled out by those checks. Their pilots used dev queries only and say nothing about H1.

| | |
|---|---|
| New code | Config for Qwen4-35B-A3B; PlanCraft and MATH-500 environments in `runtime/envs/`; the cross-cell descriptive panel (Delta_info against single-agent accuracy). |
| Reused | The whole H1 to H3 pipeline unchanged. |
| Runs | PlanCraft 150 x R = 3. MATH-500 150 x R = 3 (no external feedback; expect near zero). Qwen4-35B-A3B on the four benchmarks, 150 x R = 3. Optional thinking-on single-agent competitor, about 900 runs. |
| Output | Per-cell Delta_info with CIs; descriptive panel without a fitted curve; H3 replications in MuSiQue and PlanCraft. |
| Done when | Each cell satisfies the M0 guards (own `max_tokens`, truncation under 0.5%); each cell is reported whatever its sign. |

## 4. Order of work and dependencies

| Step | Needs |
|---|---|
| M0 | Runtime working against a served model |
| M1 | M0 guards and band confirmed |
| M2 | Can run in parallel with M1 once the runtime supports retrieval |
| M3 | M1 and M2 data; pre-registration before confirmatory analysis |
| M4 | M3 verdict on H1 |
| M5 | Independent of M1 to M4 for the runs; its analysis uses the ladder from M4 |
| M6 | M3 for the pipeline; can start once M1 is stable |

## 5. Testing and conventions

- All tests are offline: a fake LLM for the runtime, synthetic records for the analysis. Each
  statistic ships with a test that has a known answer (informative world gives Delta_info well
  above 0; uninformative gives about 0 with a CI covering 0; lambda tuning hits B*; bootstrap
  lower bound on a known mean; no query in both train and test; decision table; spend rule).
- `uv run pytest` and `uv run ruff check . && uv run ruff format .` before every commit.
- Records are append-only JSONL. Re-running an experiment resumes by skipping finished episodes.
- Pre-registered and frozen: candidate list and prompts, B* rule and spend rule, query splits, embedder, learners and their
  hyperparameters, split seeds, bootstrap seed and B, MuSiQue index hash, N per cell.
- Splits are frozen id lists in `configs/splits/`, written by `scripts/make_splits.py`, and share no
  query: WorkBench 60 dev / 100 control / 530 eval (all 690 tasks), MuSiQue 100 dev / 850 eval. Dev is
  used for prompts, candidate design, smoke and pilot only.

## 6. Analysis design choices worth knowing about (H1, implemented)

| Choice | Why |
|---|---|
| Decision instance = (query, step-1 seed); queries are the grouping unit | Several step-1 seeds add data without breaking CV or the bootstrap |
| Success model per candidate on seed-level outcomes | Uses every run; no information thrown away by averaging first |
| Cost model: per-candidate ridge on the same features | Cost depends on step 1 (a longer run after an error) and a closed-loop policy should be allowed to use that |
| lambda tuned by bisection on inner out-of-fold predictions | Tuning on in-sample predictions would make both policies look cheaper than they are |
| Fallback to the best fixed arm within budget, picked by inner CV | Keeps the query-only router a fair opponent; same rule for both policies |
| Spend rule compares pi_CL with the allowance B*, not with what pi_OL spent | pi_OL may also spend B*, but often does best with a cheap fixed arm. When that is `alone`, any escalation costs more, so the earlier rule ("pi_OL spent at least as much") rejected nearly every true gain in simulation (0-6% accepted at +13 to +18 points when `alone` or no arm was best). The new rule accepted 98-100% of them, with 2 false positives in 240 worlds where step 1 is useless |
| Bootstrap resamples groups, not single queries | Tasks from one template tend to gain or lose together; treating them as independent makes the interval too narrow |
| CV folds are grouped by query, not by template | Both routers may then learn a template from its other tasks, which is how a deployed router would meet them. Results are for new tasks of known templates |
| Delta_info is averaged over 10 splits | On 100 queries the split alone moved it between -4.3 and +3.3 points |
| Bootstrap uses out-of-fold per-query differences | Does not refit models in each draw (that would need nested CV); the interval is conditional on the CV procedure |
| Hashing embedder by default | Stateless: nothing to leak across folds, runs offline |
