# Post-H1 Assessment & Research Direction (2026-12-22)

Snapshot of the completed, pre-registered H1 evaluation runs on **WorkBench** (`results/h1-workbench-1`, 530 queries, 25,440 episodes) and **MuSiQue** (`results/h1-musique-1`, 850 queries, 40,800 episodes) on `Qwen/Qwen3.5-4B` FP8 (thinking off, vLLM 0.35.0, NVIDIA L40S, commit `d06375df`), followed by the empirical claims they license and the prioritized next steps.

---

## 1. H1 Results Summary

Both runs passed `scripts/check_run.py` (0 missing/unexpected/repeated episodes; truncation under 0.5% in both arms) and `scripts/frozen_items.py --check docs/preregistration.md` (all 18 frozen items match).

| Benchmark | Role | Learner / Embedder | $\pi_{\text{OL}}$ Acc (Tokens) | $\pi_{\text{CL}}$ Acc (Tokens) | Fallback (OL / CL) | $\Delta_{\text{info}}$ (90% CI) | Spend OK (vs OL) | $\Delta_{\text{CL}}$ (90% CI) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **WorkBench** ($N=530$, 69 groups) | Primary (decides H1) | Hashing + Logistic (`h1_workbench.json`) | 0.570 (91,678) | 0.567 (86,071) | 0% / 0% | **-0.4 pts** `[-1.2, +0.4]` | True (`-6%`) | **-4.9 pts** `[-9.1, -1.1]` | **`null_bound`** |
| WorkBench | Secondary | Sentence + Logistic (`h1_workbench_sentence.json`) | 0.559 (92,371) | 0.564 (88,520) | 0% / 0% | **+0.5 pts** `[-0.0, +1.0]` | True (`-4%`) | **-6.0 pts** `[-9.8, -2.4]` | `inconclusive` |
| WorkBench | Secondary | Hashing + GBDT (`h1_workbench_gbdt.json`) | 0.559 (86,068) | 0.555 (82,752) | 0% / 2% | **-0.4 pts** `[-1.1, +0.4]` | True (`-4%`) | **-4.0 pts** `[-7.9, -0.2]` | `inconclusive` |
| **MuSiQue** ($N=850$, 339 groups) | Primary (beside WB) | Hashing + Logistic (`h1_musique.json`) | 0.443 (28,126) | 0.431 (25,786) | 4% / 24% | **-1.2 pts** `[-2.0, -0.4]` | True (`-8%`) | **-1.2 pts** `[-2.8, +0.5]` | `inconclusive`* |
| MuSiQue | Secondary | Sentence + Logistic (`h1_musique_sentence.json`) | 0.451 (27,557) | 0.445 (25,876) | 0% / 6% | **-0.6 pts** `[-1.3, +0.2]` | True (`-6%`) | **+0.1 pts** `[-1.9, +2.0]` | `inconclusive`* |
| MuSiQue | Secondary | Hashing + GBDT (`h1_musique_gbdt.json`) | 0.434 (26,397) | 0.432 (24,791) | 22% / 36% | **-0.3 pts** `[-0.9, +0.4]` | True (`-6%`) | **-1.1 pts** `[-2.6, +0.4]` | `inconclusive`* |

\* Formally `inconclusive` only because the positive control was WorkBench-only (`control_passed=None`). All three MuSiQue 90% CIs sit strictly inside `[-3, +3]` points, and primary $\Delta_{\text{info}}$ is negative in all 10 CV splits (`-1.7` to `-0.4` pts).

### Oracle Headroom & Best Fixed Arms (Branch Arm)

- **WorkBench:** Best fixed arm is `debate` (`55.1%`, 114,936 tok; `alone` `42.5%`, 43,683 tok; `critic` `50.6%`, 53,597 tok). Split-seed perfect routing adds **`+1.7` pts** (`90% CI [+0.2, +3.1]`, same-seed upper limit `+14.2` pts; oracle `56.8%`). Notably, $\pi_{\text{OL}}$ (`57.0%`, 91.7k tok) already matches the split-seed oracle while saving 20% tokens vs. `debate`.
- **MuSiQue:** Best fixed arm is `random_dag` (`45.6%`, 34,737 tok; `alone` `42.3%`, 7,545 tok; `critic` `42.5%`, 11,009 tok; `two_level` `42.3%`, 52,295 tok; `debate` `42.2%`, 30,429 tok; `planner_executor` `39.5%`, 26,975 tok; `verifier` `38.0%`, 21,951 tok). Split-seed perfect routing adds **`+4.4` pts** (`90% CI [+2.9, +5.9]`, same-seed upper limit `+15.7` pts; oracle `50.1%`). Neither $\pi_{\text{OL}}$ (`44.3%`) nor $\pi_{\text{CL}}$ (`43.1%`) beats `random_dag`.

---

## 2. Licensed Empirical Claims & Required Caveats

### What We Can Claim
1. **H1 is not supported on either benchmark:** Across hashing+logistic, sentence embeddings, and GBDT, observing step 1 fails to improve continuation routing at matched total tokens.
2. **Bounded null on WorkBench (`null_bound`):** A router of this class learned from 530 queries gains less than 3 percentage points from step 1 (positive control passed 20/20 with 0 false alarms; sensitivity simulation shows $\ge 5$ pt gains are detected in 100/100 runs and 3.2 pt gains in 83/100 runs).
3. **Two distinct failure modes behind the null:**
   - *Headroom exhaustion on WorkBench:* Open-loop routing already saturates the split-seed oracle (`57.0%` vs. `56.8%`).
   - *Variance / noise penalty despite headroom on MuSiQue:* Split-seed oracle headroom exists (`+4.4` pts), yet conditioning on raw step-1 text increases fallback (`4% -> 24%`, `22% -> 36%` GBDT) and degrades accuracy (`-1.2` pts).
4. **Architectural lock-in / branching tax ($\Delta_{\text{CL}}$, descriptive):** Forcing multi-agent topologies to branch from a shared generic step 1 costs **`-4.9` pts** (`90% CI [-9.1, -1.1]`) relative to native open-loop routing on WorkBench (`61.6%` at 90.4k tok vs. `56.7%` at 86.1k tok) and **`-1.2` pts** (`[-2.8, +0.5]`, +16% tokens) on MuSiQue.
5. **Fixed-scaffold cost–accuracy reality check (descriptive):** On MuSiQue, expensive structured teams (`two_level`, `debate`, `planner_executor`, `verifier`) tie or underperform `alone` (`42.3%` at 7.5k tok).

### What We Must Not Claim
- Do **not** claim step 1 contains zero signal or is worth $< 3$ pts in principle (`null_bound` bounds this router class at this sample size; 17% of 3.2-pt planted signals end as `null_bound`).
- Do **not** call MuSiQue a formal `null_bound` (no MuSiQue positive control).
- Scope claims to one 4B non-thinking model (`Qwen3.5-4B`), step-1 decision points, and the 8 frozen candidate scaffolds until replication cells run.

---

## 3. Research Direction & Prioritized Next Steps

Per [PLAN.md](PLAN.md), **H2 ($K=2$ gate) is skipped** because H1 is not supported.

### Phase 1 — Zero-GPU Forensics & H3 on Existing Frozen Runs (Immediate)
1. **Explain the `-4.9` pt native-vs-branch gap ($\Delta_{\text{CL}}$):** Compare native vs. branch accuracy and tokens per fixed candidate on WorkBench and MuSiQue, and inspect whether step-1 actions (e.g., `state_changed`, tool choice, errors) explain why native topologies outperform branched continuations.
2. **Analyze MuSiQue's `+4.4` pt oracle headroom:** Identify which candidate pairs drive the oracle gain and test whether step-1 signals—including logged oracle `recall@k`, hop count, `entity_in_context`, `p_true`, and flags—separate winning candidates. This distinguishes *"step 1 lacks routing signal"* from *"high-dim text features hid compact signal."*
3. **Pre-register, build, and run H3 (`feedback_value/h3/`):**
   - Implement proper token cost charging for `p_true_tokens` and `probe_tokens` in `feedback_value/analysis/`.
   - Compare full step-1 (`step1_features`), agent-only (`with_observation=False`), and compact uncertainty-only (`query_plus_uncertainty`, ~14 dims) on the exact same frozen splits and $B^*$ allowances.

### Phase 2 — Low-Cost Dev-Split Timing Probe (~$5, Zero Eval Contamination)
- Run the dev-split experiment in [commit-check-spec.md](commit-check-spec.md) (check before vs. after the first write + `undo_last_change` counterfactual).
- Connects directly to the `-4.9` pt branching tax: both investigate the cost of acting *after* an action commits state. If positive on dev, it provides a sharp mechanistic positive counterpart ("when timing *does* matter") for Paper A; if negative, drop cheaply.

### Phase 3 — Pruned, High-Impact Paper A Completion
Avoid over-scoping M5–M6 across 3 models and 4 benchmarks. Prioritize the two investments that turn a rigorous negative result into a top-venue paper:
1. **H4 Matched-Compute Audit:** Evaluate 1–2 published adaptive/closed-loop controllers (e.g., MANTA, DynaFlow) under the exact same token ledger and budgeted single-agent / open-loop curve, testing whether published gains stem from unmatched extra compute rather than execution-feedback value.
2. **One Clean Model Replication:** Replicate H1 on one distinct backbone (`Gemma 4 E4B` or a higher-capability model) to answer *"does a different/stronger model flip the sign?"*

---

## 4. Phase 1 Findings (2026-12-22, Completed Offline on Frozen Runs)

### 4.1 Native vs. Branch Forensics: Irreversible State Mutation Explains WorkBench's `-4.9` pt $\Delta_{\text{CL}}$

Comparing every candidate's native vs. branched accuracy on WorkBench ($N=530$) and inspecting `feedback_value/runtime/continuations.py` reveals a single mechanistic pattern: **deliberation before writes helps; deliberation after writes collapses.**

| Candidate | WorkBench Branch | WorkBench Native | Diff (B − N, 90% CI) | When `state_changed=True` ($n=57$, 10.8%): B vs. N | When `state_changed=False` ($n=473$): B vs. N |
|---|---:|---:|---:|---:|---:|
| `alone` | 0.425 | 0.414 | `+1.1` `[-0.6, +2.9]` | 0.351 vs. 0.377 (`-2.6`) | 0.434 vs. 0.419 (`+1.6`) |
| `sc` | 0.420 | 0.418 | `+0.2` `[-2.2, +2.4]` | 0.342 vs. 0.404 (`-6.1`) | 0.430 vs. 0.420 (`+1.0`) |
| `planner_executor` | 0.493 | 0.572 | **`-7.8`** `[-12.5, -3.3]` | **0.360 vs. 0.588 (`-22.8`)** | 0.510 vs. 0.570 (`-6.0`) |
| `verifier` | 0.435 | 0.358 | **`+7.7`** `[+4.7, +10.9]` | 0.193 vs. 0.114 (`+7.9`) | 0.464 vs. 0.387 (`+7.7`) |
| `critic` | 0.506 | 0.226 | **`+27.9`** `[+22.3, +33.5]` | 0.250 vs. 0.079 (`+17.1`) | 0.536 vs. 0.244 (`+29.2`) |
| `two_level` | 0.473 | 0.492 | `-1.9` `[-5.5, +1.8]` | 0.342 vs. 0.447 (`-10.5`) | 0.489 vs. 0.498 (`-0.9`) |
| `debate` | 0.551 | 0.624 | **`-7.3`** `[-11.8, -2.8]` | **0.382 vs. 0.614 (`-23.2`)** | 0.571 vs. 0.625 (`-5.3`) |
| `random_dag` | 0.519 | 0.573 | **`-5.3`** `[-9.2, -1.6]` | **0.276 vs. 0.570 (`-29.4`)** | 0.549 vs. 0.573 (`-2.4`) |

- **Why `debate`, `planner_executor`, and `random_dag` lose in branch mode:** In native mode they plan/debate *before* step 1 (0% writes committed). When step 1 already mutates the database (`state_changed=True`), branching into them drops accuracy by **22.8 to 29.4 points**; even when `state_changed=False`, unguided step-1 context still costs 2.4–6.0 points.
- **Why `critic` and `verifier` reverse sign (`+27.9` and `+7.7` pts in branch mode):** By construction in `continuations.py`, native `critic` and `verifier` run a *full solver attempt first* (committing writes!) before critiquing/verifying, causing native `critic` to collapse to `22.6%` (`7.9%` when `state_changed=True`), whereas branched `critic` critiques after step 1 (before writes 89.2% of the time), reaching `53.6%` when `state_changed=False`.
- **MuSiQue mirror-image control (read-only, `state_changed = 0/850`):** With zero irreversible mutations, branching does *not* collapse `debate` (`+1.6`), `two_level` (`+2.0`), or `random_dag` (`+2.8`, `[+1.0, +4.7]`), and branch oracle (`50.1%`) slightly exceeds native oracle (`48.2%`).

### 4.2 MuSiQue Oracle Headroom Forensics: Difficulty Prediction $\ne$ Routing Signal

- **Where the `+4.4` pt split-seed oracle comes from:** `65%` (`+2.88` pts) comes from switching `random_dag` $\to$ `sc` on `10.9%` of queries (`92.5/850`); the 2-arm oracle `random_dag + sc` captures `+3.15` pts (`[+2.02, +4.30]`).
- **Why step 1 cannot predict the switch:** `random_dag` is the best fixed arm across **every** major stratum:
  - Hop count: 2-hop (`51.0%`), 3-hop (`41.8%`), 4-hop (`36.3%`).
  - **Oracle step-1 gold paragraph hits (`step1_gold_hits`):** 0 hits (`32.6%`, $n=96$), 1 hit (`46.9%`, $n=581$), 2+ hits (`48.8%`, $n=173$).
  - `p_true` quartiles: Q1 (`39.5%`), Q2 (`45.6%`), Q4 (`57.5%`), tied in Q3 (`40.0%` vs. `sc` `40.1%`).
- **Key statistical insight:** Step-1 signals strongly predict **overall success probability** (`+16` to `+18` pt vertical shift across `step1_gold_hits` and `p_true`), yet shift all 8 candidates in parallel. Every scalar step-1 signal (`step1_gold_hits`, `hop_num`, `p_true`, `logprob_mean`, `entropy_mean`, `entity_in_context`, `step1_tokens`) has $|r| \le 0.073$ with `(cand_acc - random_dag_acc)`.

### 4.3 H3 Feature & Uncertainty-Telemetry Ablations (`results/h3_workbench.json`, `results/h3_musique.json`)

Evaluated via `feedback_value/h3/analyze.py` on the exact same 10 × 5 CV splits and per-fold $B^*$ allowances, charging `p_true_tokens` (`245` tok WB, `211` tok MuSiQue) and `probe_tokens` (`611` tok WB, `657` tok MuSiQue) per `docs/preregistration_h3.md`. All 18 H1 frozen items remain intact.

| Policy (dims) | WorkBench Acc (vs. `pi_ol`) | WorkBench Spend (FB) | MuSiQue Acc (vs. `pi_ol`) | MuSiQue Spend (FB) |
|---|---:|---:|---:|---:|
| `pi_ol` (256) | 0.570 (ref) | 91,678 (0%) | 0.443 (ref) | 28,126 (4%) |
| `full` (771) | 0.567 (`-0.4` `[-1.2, +0.4]`) | 86,071 (0%) | 0.431 (`-1.2` `[-2.0, -0.4]`) | 25,786 (24%) |
| `no_obs` (512) | 0.569 (`-0.2` `[-0.8, +0.5]`) | 87,743 (0%) | 0.432 (`-1.1` `[-1.8, -0.5]`) | 26,253 (20%) |
| `uncertainty` (270, +`p_true_tok`) | 0.568 (`-0.2` `[-0.6, +0.1]`) | 88,526 (0%) | 0.440 (`-0.2` `[-0.5, +0.1]`) | 26,986 (8%) |
| `uncertainty_free` (268) | 0.567 (`-0.3` `[-0.6, -0.0]`) | 88,215 (0%) | 0.439 (`-0.3` `[-0.6, -0.1]`) | 26,980 (6%) |
| `uncertainty_probe` (274, +`probe_tok`) | 0.566 (`-0.4` `[-0.9, +0.0]`) | 88,493 (0%) | 0.444 (`+0.2` `[-0.3, +0.6]`) | 27,579 (2%) |
| `query_plus_flags` (259) | 0.569 (`-0.1` `[-0.5, +0.3]`) | 88,646 (0%) | 0.442 (`-0.0` `[-0.1, +0.0]`) | 27,348 (4%) |

Key paired H3 contrasts:
- **Observation adds zero marginal value:** `full - no_obs` = **`-0.2` pts** `[-0.5, +0.2]` (WorkBench), **`-0.1` pts** `[-0.5, +0.4]` (MuSiQue).
- **Compact telemetry removes the MuSiQue variance penalty, yet still yields zero gain over `pi_ol`:** On MuSiQue, `full - uncertainty` = **`-1.0` pts** `[-1.7, -0.3]` (and fallback drops `24% -> 8%`), proving that 512 dims of noisy step-1 text caused H1's `-1.2` pt drop—yet once removed, `uncertainty - pi_ol` is still **`-0.2` pts** `[-0.5, +0.1]` (WorkBench: **`-0.2` pts** `[-0.6, +0.1]`).
- **Implication:** Phase 1 closes the "weak high-dimensional router" objection on both benchmarks and strongly elevates **Phase 2 (`commit-check-spec.md`)** because the single biggest empirical effect in all 66,240 episodes is the **23–29 pt pre-write vs. post-write gap** on WorkBench.
