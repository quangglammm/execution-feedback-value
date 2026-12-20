# Paper A implementation plan (execution-feedback-value)

> **Superseded on 2026-12-20, kept as a record of 2026-12-19.** The pilots and the positive control have run since, and
> the model, the replication model and the control changed. Current: [PLAN.md](PLAN.md), [pilots.md](pilots.md),
> [control.md](control.md), [preregistration.md](preregistration.md).

Dec 19, 2026 · @quangglammm

## Summary

H1 is almost ready to run. Main (merge of PR 1, `bb91ff4`) already holds everything the 12-19 design changed: the frozen disjoint splits, the 97% spend rule, the grouped bootstrap, the model-card sampling and the H3 probe telemetry. 134 offline tests pass. What H1 still lacks is data: the M0 pilot hasn’t run, so the `max_tokens` guards are still 4096 placeholders and the 40–60% accuracy band is unconfirmed.

Three small pieces of code must land **before** the main runs, because the records can’t be fixed afterwards:

1. **Step-1 token uncertainty.** Save the step-1 token logprobs with their top-5 alternatives, and add a one-token P(True) call. Main keeps only the mean logprob and mean entropy, which is too little for a fair uncertainty-only selector (H3) or a VoS-style rival.
2. **Probe cost.** Charge `probe_tokens` (and the P(True) call’s tokens) to any policy that uses those features, as the design says. Today this is only a comment.
3. **Pre-registration.** A script that writes out every frozen item: prompt hash, index hash, splits hash, learner, seeds.

H2 and H3 are analysis code only, with no new runs, and can be written while the H1 runs go. H4, PlanCraft, MATH-500 and the replication models need new runtime code and about 36k more episodes, plus the replication.

**Proposed order:** pilot → positive control → pre-registration → main runs (H2/H3 code written during the runs) → H1, H2, H3 readouts → H4 audit and the secondary cells. The six proposed additions are in a separate, optional section with costs. Three of them (4–6) would change the frozen design, so they have to be decided before the pre-registration.

## Where the code stands on main

Four of the five 12-19 design changes are fully in the code; the fifth, the probe cost, is logged but not yet charged. Checked against `bb91ff4` on 2026-12-19.

| 12-19 design item | In the code | Where |
| --- | --- | --- |
| Frozen disjoint splits (WorkBench 60/100/530, MuSiQue 100/850) | Yes | `configs/splits/*.json`, written by `scripts/make_splits.py`; `test_splits.py` checks that no split shares a query |
| Spend rule: same allowance B\*, π\_CL tuned to 97% of it, extra spend vs π\_OL reported | Yes | `analysis/info_value.py` (`headroom = 0.03`), `h1/analyze.py` prints `extra_spend_vs_ol` |
| Bootstrap over groups (69 WorkBench templates, 339 MuSiQue linked groups) | Yes | `analysis/bootstrap.py`; `Step1Record.group` (schema 3); MuSiQue groups from shared single-hop facts in `envs/musique.py` |
| Model-card sampling (T 0.7, top\_p 0.8, top\_k 20, presence 1.5) | Yes | all three H1 configs; `runtime/llm.py` sends top\_k through vLLM |
| H3 uncertainty probe (confidence, entity, hedging, logprob, entropy) | Logged (means only, see gap 2), not yet charged | `runtime/telemetry.py`; `analysis/features.py` has `query_plus_uncertainty` |

Also on main and tested: the branching runtime with all 8 candidates and the token ledger, WorkBench (all 690 gold answers replay as correct), the closed-pool MuSiQue retriever, fault injection, the smoke test with its sanity checks, the pilot report, and the full H1 analysis (Δ\_info, Δ\_CL, oracle, positive control, decision rule).

Not yet on main: anything for H2, H3 or H4 beyond shared pieces, the PlanCraft and MATH-500 environments, a pre-registration, and any pilot results. The smoke test has run on your GPU box: its fixes are in PR 1. The pilot has not run.

## Gap list by hypothesis

The gaps are 15 pieces of work, ordered by when they block something. “Before runs” means the records or the frozen design depend on it, so it must land before the main H1 runs.

| # | For | Gap | Kind | Size | Must land |
| --- | --- | --- | --- | --- | --- |
| 1 | Shared | M0 pilot: set each benchmark’s `max_tokens` guard (< 0.5% truncated calls), confirm single-agent accuracy in 40–60% (else switch to the 4B), measure σ̂ | Runs on your GPU | \~1k episodes | Before runs |
| 2 | H3 | Save the step-1 token logprobs and their top-5 alternatives on `Step1Record` (schema 4), and add a one-token P(True) call with its own token count. VoS uses 14 estimators built from these; our records keep two means and a verbalized confidence, which VoS found weak (1.0 at 86% of Gemma’s steps). Without the log, recovering them would take an extra GPU re-scoring pass and would only be approximate. **Coded 2026-12-20, offline tests only; still to be run on the real model** | Runtime + analysis | \~1 day | Before runs |
| 3 | H3 | Charge `probe_tokens` and the P(True) tokens to any policy that uses those features, in the cost table that λ tuning and the spend rule read. The uncertainty-only selector uses P(True) but not the probe (decided 2026-12-20), so it pays only the P(True) tokens | Analysis | \~0.5 day | Before H3 readout |
| 4 | H1 | Pick the primary learner (logistic or GBDT) and report the other as a robustness check; today it’s a CLI flag | Decision | — | Before runs |
| 5 | H1 | Add supporting-paragraph recall@k per arm and the truncation rate per arm to the H1 report (both are in the pilot report, not in `h1/analyze.py`). Fix `oracle()`: pick the best arm on two seeds and score it on the other two, averaged over both directions. Today it picks and scores on the same 4 seeds, which reports 84% for eight identical 50% arms (64% for two) | Analysis | \~0.5 day | Before H1 readout |
| 6 | H1 | Let `h1/analyze.py` read the positive control on its own, without a main run; today the GPU script passes the control files in twice | Analysis | \~0.5 day | Before control |
| 7 | H1 | Run the positive control: 100 queries × 8 candidates × R = 4 = 3,200 episodes. The H1 file says ≈ 1,600, which matches R = 2; see open questions | Runs | 3.2k episodes | Before runs |
| 8 | Shared | `docs/preregistration.md` plus `scripts/freeze.py`, which prints the hashes of the prompts, splits and MuSiQue index, the learner, the B\* rule, and the fold and bootstrap seeds | Code + doc | \~1 day | Before runs |
| 9 | H1 | Main runs. WorkBench: 530 × 8 × 4 = 16,960 branched + 8,480 native. MuSiQue: 850 × 8 × 4 = 27,200 branched + 13,600 native | Runs | 66k episodes | — |
| 10 | H2 | `h2/analyze.py`: K = 2 gate (alone vs best team picked in inner CV), alone vs self-consistency gate, the contrast 2·Δ\_K2 − Δ\_K8 with a paired grouped bootstrap, oracle shares (with the split-seed oracle of #5, since the inflation grows with K), routed share per arm, skipped unless H1 passed | Analysis | \~2 days | During runs |
| 11 | H3 | `h3/analyze.py`: the three feature sets (full, no observation, uncertainty only; the last without verbalized confidence and the entity check, which see the tool’s result and go to a side analysis) on the same folds and B\*, paired grouped bootstrap of the two differences; MuSiQue variant with retrieved text vs BM25 scores vs uncertainty. The BM25 scores need no logging: a small script recomputes them from the saved search query (`tool_args`) and the frozen index | Analysis | \~2 days | During runs |
| 12 | H3, H4 | PlanCraft environment (N = 150, R = 3, used by H3’s replication and H4’s transfer readout) and MATH-500 (no tools; step 1 = the first reasoning turn) | Runtime | \~3 days | After H1 runs |
| 13 | H2 | Thinking-on single agent with a fixed thinking budget and a forced answer turn (exploratory, \~900 runs). Needs an episode token budget in the runtime | Runtime + runs | \~1 day + 0.9k | After H1 runs |
| 14 | H4 | MANTA reimplementation (checked against its paper), DynaFlow wrapper, single-agent curve (16-sample self-consistency pool + budgeted single agent at 3–4 budgets, reusing #13’s budget), `h4/analyze.py` | Runtime + analysis | \~6–8 days | Independent |
| 15 | H3, replication | Configs and serving for Ministral 3 8B (check its vLLM tool parser) and Qwen4-35B-A3B; the cross-cell descriptive panel | Config + analysis | \~1–2 days | After H1 runs |

Sizes are working days of code with review, not counting run time. Episode counts are from the overview files.

## Milestones

Eight milestones, M0 to M7. The main H1 runs (M3) wait on three gates: the pilot sets the guards, the positive control proves the pipeline can see a signal, and the pre-registration freezes the design. H2, H3 and H4 code is written while the GPU runs.

*Diagram: The main H1 runs start only after the pilot, the control and the pre-registration (milestones M0–M7 and what gates what)*

The main line runs left to right; the lower boxes run alongside it and feed the milestone their arrow points to.

| Milestone | Gaps it closes | Episodes | Done when |
| --- | --- | --- | --- |
| M0 Pilot (dev split) | 1 | \~1k (WorkBench 60 × 3 candidates × R = 2; MuSiQue 100 × 3 × 2) | Each benchmark has a guard with < 0.5% truncated calls; single-agent accuracy in 40–60% or the switch to the 4B is made; σ̂ measured |
| M1 Positive control | 6, 7 | 3.2k | Δ\_info lower bound > 0 on the 100 control queries. If it fails, fix the pipeline before anything else |
| M2 Pre-registration | 2, 3, 4, 5, 8 | — | `docs/preregistration.md` committed with the hashes from `scripts/freeze.py`; the optional additions that change the design are decided |
| M3 Main H1 runs | 9 | 66k | Every (query, candidate) cell has its R seeds on both arms; truncation < 0.5% per arm; MuSiQue cache replays byte-identical |
| M4 H1 readout | — | — | `h1/analyze.py` run once on the frozen data with the pre-registered seed; WorkBench decides, MuSiQue reported beside it |
| M5 H2 and H3 readouts | 10, 11 | — | Run in the fixed order H1 → H2 → H3; H2 skipped if H1 isn’t supported; both checked on synthetic data with known answers first |
| M6 H4 audit | 13, 14 | \~13.6k (3.6k controller + \~10k single-agent) + 0.9k thinking-on | MANTA matches its paper within a stated tolerance; every controller call is in the ledger; verdict per controller and benchmark |
| M7 Secondary cells and replication | 12, 15 | \~21.6k (PlanCraft 3.6k, MATH-500 3.6k, Qwen4-35B-A3B 14.4k) + the Ministral 3 8B replication | Each cell passes its own M0 guards; results reported whatever their sign |

Total without the Ministral replication: about 106k episodes, M0 to M5 being about 70k of them. At the 1,000 episodes per hour that the earlier cost estimate assumed, that is about 106 H100-hours. The pilot will measure the real rate.

## Optional: the six proposed additions

None of these is in the plan above until you choose it. Checked against the related work on 2026-12-20. Together they add about 7–8k episodes (7% on top of the 106k) and 9–12 days of code. Items 1–3 need no new main runs, but item 1 needs the extra step-1 logging of gap 2 first. Items 4–6 change the frozen design (the decision points, the candidate set, the benchmarks), so they must be decided before the pre-registration (M2).

| # | Addition | New code | New episodes | GPU time | Decide by | My take |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Rival policies on our branched table: a VoS-style uncertainty trigger, a STEPGATE-style gate (continue, retry, or escalate, mapped to alone, self-consistency and best team), a DATS-style query router (problem-text features, λ bisected to a cost target) | \~2 days in `analysis/`, reusing the K = 2 gate and the feature blocks | 0 | 0 | Logging (gap 2) before the runs; the analysis any time, or before M2 if confirmatory | Yes, as exploratory readouts beside H1 and H3, described as step-1 adaptations: online VoS never acts before step 3, and STEPGATE’s main lever is a stronger model (item 5). Its error and empty-result signals rarely fire at step 1 (one empty result and no errors in a 10-query smoke run) |
| 2 | Oracle headroom: oracle Δ\_info next to the share π\_CL captures, (π\_CL − π\_OL) / (oracle − π\_OL) | \~0.5 day, on top of the split-seed oracle fix in gap 5 | 0 | 0 | Any time | Yes, with that fix, so a null reads as a bound rather than a weak learner |
| 3 | Noise floor: the accuracy spread between the R = 4 seeds of one candidate from the same s₁, plus a same-seed repeat on a few dev episodes to measure FP8 nondeterminism | \~0.5 day | \~100 (repeat check) | < 0.1 h | Any time | Yes |
| 4 | A later decision point: run alone to step 3, snapshot, branch the K = 2 gate with R = 2 on about 200 WorkBench eval queries | \~3 days: stop-at-step-t in the agent, a `decision_step` field (schema bump), per-step analysis | \~1–2k | 1–2 h | Before M2 | Yes: it answers “step 1 is the least informative moment to look”, and online VoS itself only acts from step 3 on |
| 5 | Stronger-model escalation as a candidate: hand s₁ to Qwen4-35B-A3B | \~2 days: a second model endpoint inside a team, the ledger split by model | \~2.1k (530 × R = 4, WorkBench) | \~2 h on a second, larger GPU, or served in turn | Before M2 | Exploratory only: a 35B token isn’t a 9B token, so it can’t sit inside the one-budget matching without a new cost rule |
| 6 | ALFWorld, shared with VoS: 150 queries, K = 8, R = 3 | \~3–4 days: environment, tools, scoring, snapshot of the game state | \~3.6k | \~4 h | Before M2 if it replaces a cell | Beside MATH-500, not in its place: H3’s boundary panel needs MATH-500 as the cell with no environment feedback |

GPU time uses the same 1,000 episodes per hour as above.

## Open questions

The first four are needed before the pre-registration; the last two can wait.

- [ ] **Which optional additions to adopt.** My suggestion: 2 and 3 (with the oracle fix); 1 as exploratory once gap 2 is in; 4, at about 3 extra days of code; 5 as exploratory; 6 optional, beside MATH-500.
- [ ] **Positive-control seeds.** R = 4 gives 3,200 episodes. The H1 file’s ≈ 1,600 matches R = 2. Which one?
- [ ] **Primary learner.** Logistic regression (simpler, my suggestion) or GBDT, with the other reported as a robustness check.
- [ ] **Ministral 3 8B replication size.** The full H1 design again is about 66k episodes. A reduced replication (300 queries per benchmark, R = 2) is about 15k.
- [ ] **MATH-500 step 1.** It has no tools, so step 1 has to be defined. Suggestion: the first reasoning turn, cut at a fixed token count.
- [ ] **How code lands.** One branch and PR per milestone (M2 code, H2/H3, H4, secondary cells), each with one-line conventional commits, as before.
