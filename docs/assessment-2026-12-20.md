# Paper A Process Assessment (2026-12-20)

Snapshot and critical review of the Paper A experimental process as of commit `bdaaee0` (plus uncommitted local changes on `conf/gpu-server`). Intended as a pick-up-later reference before deciding between freezing H1 and testing the commit-check pivot.

---

## 1. Current State

| Stage | Status | Notes / Source |
|---|---|---|
| M0 pilots (`Qwen3.5-9B`, `Qwen3.5-4B`) | **Done** | 9B exceeded 60% cap on WorkBench (71.7%); **Qwen3.5-4B** selected (55.0% WorkBench, 43.0% MuSiQue). Guards (`4096` / `8192`) passed `< 0.5%` truncation. ([pilots.md](pilots.md)) |
| H1 positive control | **Passed (redesigned)** | First design (injected timeout on 100 WorkBench queries) **failed**: 4B retried 97% of the time, leaving ≤ 1.2 pts value of knowing. Redesigned with 10-split CV averaging + synthetic planted flips (`feedback_value/h1/control.py`): 20/20 detected, 0/20 false alarms. ([control.md](control.md)) |
| Pre-registration & freeze tooling | **Draft, uncommitted** | [preregistration.md](preregistration.md) is still `DRAFT`; `scripts/frozen_items.py` and `scripts/check_run.py` are implemented locally on `conf/gpu-server`. |
| Main H1 runs (WorkBench 530 / MuSiQue 850) | **Not started** | Eval splits untouched. GPU runbook ready ([gpu-walkthrough.md](gpu-walkthrough.md)). |
| H2, H3, H4 & secondary cells | **Planned** | Analysis/runtime code and secondary models/benchmarks (Gemma 4 E4B, Qwen4-35B-A3B, PlanCraft, MATH-500) not yet built. ([PLAN.md](PLAN.md)) |
| Commit-check pivot proposal | **Draft spec, not built** | [commit-check-spec.md](commit-check-spec.md): ~1 GPU hr dev-split test of pre-commit vs. post-commit verification + `undo_last_change` counterfactual. |

---

## 2. What Is Strong

- **Leakage & pre-registration discipline:** Disjoint frozen splits (`configs/splits/`), `scripts/check_run.py` hiding accuracy until completeness and truncation pass, automated hash enforcement (`scripts/frozen_items.py`), and transparent documentation of the failed first control and post-hoc 10-split estimator change.
- **Statistical rigor caught real bugs early:**
  - Fixed same-seed oracle inflation (`routing_gain` now picks on half the seeds and scores on the other half).
  - Caught high CV split variance on 100 queries (`-4.3` to `+3.3` pts across fold seeds) and stabilized `Delta_info` by averaging over 10 fixed splits.
  - Grouped bootstrap by WorkBench task template / MuSiQue shared-fact clusters.
  - Replaced textbook power calculations with direct simulation at N = 530 (`scripts/h1_sensitivity.py`).
- **Clean, reproducible engineering:** Strict `runtime/` ↔ `records.py` ↔ `analysis/` boundary, append-only resumable JSONL, verified token ledger vs. vLLM counters (~0.2%), and low-cost Runpod orchestration (~$11–12 for 25k episodes on one L40S).

---

## 3. Strategic & Scientific Risks

### A. The Main Fork: H1 vs. Commit-Check ([commit-check-spec.md](commit-check-spec.md))

This is the highest-leverage decision before spending GPU hours on main eval runs.

- **Why commit-check is compelling:** The largest, cleanest empirical signal seen so far is *not* step-1 routing — it is that post-attempt verification (`verifier` check 2) hurt Qwen3.5-4B by **-15.0 ± 4.3 pts** (and 9B by -3.3 ± 2.6 pts), with **0 of 44** wrong irreversible actions (`delete`, `send`, `chart`) ever recovered after check 2, while 43 of 70 correct attempts were rejected and 23 broken ([pilots.md](pilots.md)). By contrast, on the 50 clean control queries, H1's `Delta_info` is **-0.2 pts** (90% CI `[-1.4, +0.8]`).
- **Conceptual fit with Paper A:** In [commit-check-spec.md](commit-check-spec.md), Branch C (check after) observes *more* execution feedback than Branch B (check before), yet suffers from irreversibility. Pairing B vs. C with the `undo_last_change` counterfactual cleanly separates **information gain from execution** from **cost of irreversible commitment**. That turns Paper A's question ("When is early execution feedback worth acting on?") into a sharp causal test.
- **Main risk if commit-check becomes the main paper:** WorkBench-only ("MuSiQue has nothing to commit"). Because WorkBench grades by database diff, part of B's advantage over C is structural. As the *primary* claim of a top-venue paper, it would likely need a second stateful / side-effect benchmark (e.g., τ-bench or another transactional tool environment) to establish generality.
- **Assessment:** At ~$3–5 and ~1 GPU hour total on the dev split (zero eval contamination), building and running the [commit-check-spec.md](commit-check-spec.md) gate *before* freezing and running 66k H1 episodes is clearly the highest-EV next move.

### B. H1's Reviewer Vulnerability If It Lands `null_bound`

Given current control numbers, `null_bound` is a very plausible outcome for H1. Three attack surfaces matter if you end up publishing a negative/bound result:

1. **Weak closed-loop router (`HashingVectorizer` + `LogisticRegression`):**
   - `step1_features` (`feedback_value/analysis/features.py`) stacks three 256-dim `HashingVectorizer` BoW blocks (query + agent thought/tool + observation) plus 3 binary flags = **771 features**, fit separately for 8 candidates with default `LogisticRegression` on ~424 training queries per fold.
   - Even with a single clean, constant error string in `scripts/h1_sensitivity.py`, this router recovers only ~60–65% of planted value (`+1.9` of `3.2 pts`, `+3.3` of `4.8 pts`) and calls a real 3.2-pt effect `null_bound` 17% of the time. Real step-1 observations are far more heterogeneous.
   - H1's `pi_cl` also excludes the logged step-1 uncertainty features (`logprob_mean`, `entropy_mean`, `p_true`, `hedge_rate`).
   - Although [preregistration.md](preregistration.md) scopes `null_bound` accurately (*"a router of this kind, learned from this many queries"*), reviewers may still dismiss a negative headline as *"a weak BoW logistic router trained on 424 examples."*
   - **Mitigation before freezing:** Add `--embedder sentence` (`all-MiniLM-L6-v2`) alongside `--learner gbdt` in the "Reported beside it" robustness checks of [preregistration.md](preregistration.md), and report the split-seed oracle headroom prominently so a null distinguishes *"little headroom exists"* from *"the learner missed it."*

2. **Fixed-arm Pareto compression on WorkBench:**
   - On the 50 clean control queries (`results/control-1/h1/workbench_control.json`), `planner_executor` achieves **54.0% at 50.5k tokens** — nearly tied with the best fixed arm (`debate`, **54.5% at 107.0k**) and far ahead of `alone` (**38.0% at 43.6k**) and `sc` (**36.0% at 113.8k**).
   - With `B* ≈ 81k`, `planner_executor` is comfortably affordable, so both `pi_ol` (4/5 folds) and `pi_cl` (3/5 folds) frequently fall back to a fixed arm, compressing `Delta_info` toward 0.
   - If this holds at N = 530, frame it explicitly as a substantive finding (a cheap strong fixed scaffold dominates dynamic routing) rather than letting it read as a degenerate candidate pool.

3. **"Step 1 is too early" objection:**
   - Step 1 on WorkBench is usually an initial read/search before any plan or write. If H1 is null at step 1, reviewers will immediately ask about later decision points — which connects directly to Optional Addition #4 (branching at step 3) in the Dec 19 plan and to pausing at the first write in [commit-check-spec.md](commit-check-spec.md).

### C. Positive Control Scope

- The redesigned control (`feedback_value/h1/control.py`) validates the **statistical and CV pipeline**, not that a real runtime event shifts candidate rankings.
- The failed first control (timeout injection) is worth framing as a small empirical result in its own right: trivial recoverable step-1 tool failures do not create routing value on Qwen3.5-4B because the single agent simply retries.

---

## 4. Housekeeping & Pre-Freeze Loose Ends

Items to resolve before freezing [preregistration.md](preregistration.md) or branching off to build commit-check:

- [ ] **Commit pending work on `conf/gpu-server`:** Uncommitted changes include `README.md`, `docs/PLAN.md`, `docs/gpu.md`, `docs/gpu-walkthrough.md`, `feedback_value/analysis/info_value.py`, `feedback_value/h1/analyze.py`, `scripts/serve_and_smoke.sh`, `tests/test_analysis_h1.py`, plus untracked `docs/preregistration.md`, `docs/control.md`, `docs/commit-check-spec.md`, `feedback_value/h1/control.py`, `scripts/check_run.py`, `scripts/frozen_items.py`, `scripts/h1_sensitivity.py`, and tests.
- [ ] **Reconcile stale docs:**
  - `docs/Paper A implementation plan (execution-feedback-value).md` is outdated relative to [PLAN.md](PLAN.md), [pilots.md](pilots.md), [control.md](control.md), and [preregistration.md](preregistration.md) (still says M0 hasn't run, lists Ministral 3 8B as primary replication instead of Gemma 4 E4B, lists open questions already settled). Archive or mark superseded.
  - [data.md](data.md) still states MuSiQue could not be downloaded in this checkout, though the file and pilot results are now present.
  - [PLAN.md](PLAN.md) M0 done-criteria still list `sigma-hat <= 0.25` without noting that pilots missed it (`0.41`) and that `scripts/h1_sensitivity.py` superseded it via direct N = 530 simulation.
- [ ] **Tighten `scripts/frozen_items.py` (optional but clean):** Currently hashes `runtime/`, `analysis/`, `h1/`, `records.py`, `uv.lock`, configs, and eval splits, but does not verify the WorkBench checkout commit (`49c7dfd...`) or the MuSiQue index hash (currently prose-only in [preregistration.md](preregistration.md)).
- [ ] **Remaining minor analysis gaps:**
  - `feedback_value/h1/analyze.py` does not yet include per-arm truncation rate or MuSiQue `recall@k` in its JSON/report (truncation is checked in `scripts/check_run.py`).
  - `probe_tokens` and `p_true_tokens` cost charging is not yet implemented in `feedback_value/analysis/` (does not block H1, required before H3).

---

## 5. Open Decisions When You Return

1. **Run the [commit-check-spec.md](commit-check-spec.md) dev test first?** (Recommended: yes — ~$3–5, ~1 GPU hr, zero eval contamination, answers the pivot question cleanly.)
   - Confirm the three open items in [commit-check-spec.md](commit-check-spec.md#L76-L80): 2-pt threshold on 9B, undo covering sent emails, and single review without second pass.
2. **If staying with H1 as the main claim:**
   - Add `--embedder sentence` (and optionally uncertainty-augmented closed-loop check) to the pre-registered secondary robustness readouts in [preregistration.md](preregistration.md)?
   - Decide whether to keep Optional Addition #4 (step-3 decision point on 200 WorkBench queries) as a planned follow-up if step-1 H1 lands null.
   - Freeze [preregistration.md](preregistration.md) (remove `DRAFT`, commit, push) and launch WorkBench H1 (~10–11h, ~$11–12 on L40S).
