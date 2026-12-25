# Phase 2 Commit-Check Assessment & Next-Phase Direction (2026-12-24)

Snapshot of the completed dev-split commit-check experiments (`docs/commit-check-spec.md`) on WorkBench dev (`60` queries, disjoint from eval; `2` pause seeds $\times$ `2` continuation seeds $\times$ `7` cells) across `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` FP8 (thinking off, vLLM `0.35.0`, NVIDIA L40S):

- **Dev v1 (`results/commit-check-dev-1`, schema 1, commit `6bbd25a`):** Initial run; exposed two implementation confounds (read-only Verifier schema blindness and unprompted `undo_last_change`).
- **Dev v2 (`results/commit-check-dev-2`, schema 2, commit `07df4f8`):** Clean re-run after fixing both confounds. Decides the stopping rule and Phase 3 allocation.

---

## 1. Stopping-Rule Decision

Per the pre-specified stopping rule in [commit-check-spec.md](commit-check-spec.md):

| Run | 9B `B − C` (no undo) | 4B `B − C` (no undo) | Stopping-rule verdict |
|---|---:|---:|---|
| Dev v1 (confounded, schema 1) | `+4.7 pts` `[+1.4, +9.0]` | `+17.0 pts` `[+10.5, +23.9]` | `propose_as_main_question` *(confounded)* |
| **Dev v2 (clean, schema 2)** | **`+1.9 pts` `[-1.9, +6.6]`** (`+1.85`) | **`+13.8 pts` `[+7.9, +19.9]`** (`+13.79`) | **`keep_h1_main_make_secondary`** |

**Decision:** Keep **H1 + H3** as Paper A's main claim. Keep **commit-check** as a sharp secondary causal/mechanistic analysis of one part of WorkBench's `-4.9` pt branching tax, the loss when step 1 already changed state (`-23` to `-29` pts, 10.8% of queries), from [assessment-2026-12-22.md](assessment-2026-12-22.md). Do **not** spend 530-query eval budget pivoting Paper A's main claim to pre-commit checking.

---

## 2. Dev v2 Results Summary (Clean Run, Schema 2)

Both models completed with 0 retried attempts and verified uploads (`results/commit_check_4b_v2.json`, `results/commit_check_9b_v2.json`):
- **4B:** `109/120` pauses reached a write (`11` never wrote, `58` queries), `218` episodes/cell (`1,526` total).
- **9B:** `107/120` pauses reached a write (`13` never wrote, `54` queries), `214` episodes/cell (`1,498` total).

### Cell Accuracies & Token Cost

| Cell | 4B Acc | 4B Tokens | 4B Reused A / Undo | 9B Acc | 9B Tokens | 9B Reused A / Undo |
|---|---:|---:|---:|---:|---:|---:|
| `A_no_undo` (Alone) | 0.547 | 37,992 | 0% / 0% | 0.773 | 34,900 | 0% / 0% |
| `A_undo` | 0.534 | 37,020 | 0% / 1% | 0.769 | 35,794 | 0% / 0% |
| `B_no_undo` (Check before) | **0.578** | 52,893 | 33% / 0% | **0.731** | 45,550 | 56% / 0% |
| `B_undo` | 0.595 | 53,903 | 33% / 1% | 0.718 | 45,579 | 56% / 0% |
| `C_no_undo` (Check after) | **0.440** | 56,086 | 41% / 0% | **0.713** | 42,691 | 77% / 0% |
| `C_undo` | **0.491** | 58,965 | 41% / 19% | **0.764** | 43,699 | 77% / 11% |
| `D_no_undo` (SC `m=3`) | 0.552 | 91,257 | 0% / 0% | **0.806** | 86,908 | 0% / 0% |

### Key Contrasts (Paired Query Means, 90% Template-Clustered Bootstrap CI)

| Contrast | 4B v2 (pts, 90% CI, tok diff) | 9B v2 (pts, 90% CI, tok diff) |
|---|---|---|
| **1. Main: `B − C` (no undo)** | **`+13.8`** `[+7.9, +19.9]` (`-3.2k`) | **`+1.9`** `[-1.9, +6.6]` (`+2.9k`) |
| **2a. Cause: `C(undo) − C`** | **`+5.2`** `[+0.5, +10.1]` (`+2.9k`) | **`+5.1`** `[+1.5, +9.7]` (`+1.0k`) |
| **2b. Cause: `B(undo) − B`** | `+1.7` `[-0.8, +4.7]` (`+1.0k`) | `-1.4` `[-3.2, +0.0]` (`+0.0k`) |
| **2c. Undo rate after C reject** | **32.0%** (`informative >= 20%: True`) | **46.9%** (`informative >= 20%: True`) |
| **4a. `B − A` (no undo)** | `+3.0` `[-3.7, +10.5]` (`+14.9k`) | **`-4.2`** `[-7.5, -1.0]` (`+10.7k`) |
| **4b. `C − A` (no undo)** | **`-10.8`** `[-17.4, -3.8]` (`+18.1k`) | **`-6.0`** `[-10.5, -2.4]` (`+7.8k`) |
| **4c. `B − D` (no undo)** | `+2.6` `[-4.7, +10.3]` (`-38.4k`) | **`-7.4`** `[-11.8, -3.5]` (`-41.4k`) |

### Parts & Mechanism Decomposition (Episode Counts)

| Breakdown | 4B v2 (`218` ep) | 9B v2 (`214` ep) |
|---|---|---|
| Planned write **wrong** | `102` (46.8%): B rej `69` (fixed `33`), C rej `72` (fixed `11`; C_undo fixed `23`) | `38` (17.8%): B rej `22` (fixed `4`), C rej `17` (fixed `2`; C_undo fixed `3`) |
| Planned write **right** | `116` (53.2%): B rej `76` (right `49`), C rej `56` (right `17`; C_undo right `17`) | `176` (82.2%): B rej `72` (right `53`), C rej `32` (right `11`; C_undo right `22`) |
| `wrong_both_rejected` (irreversibility) | **net `+17`** (`20 B / 3 C`) | net `+1` (`1 B / 0 C`) |
| `wrong_b_rejected_c_passed` (rubber-stamping) | **net `+4`** (`4 B / 0 C`) | net `+1` (`1 B / 0 C`) |
| `right_both_rejected` (false-alarm fragility) | **net `+14`** (`17 B / 3 C`) | net `+3` (`5 B / 2 C`) |
| `right_one_sided_reject` | net `-2` (`4 B / 6 C`) | net `-1` (`5 B / 6 C`) |
| When `C_undo` called undo after reject | `n=41`: `C=6` $\to$ **`C_undo=19`** (`B=25`) | `n=23`: `C=2` $\to$ **`C_undo=11`** (`B=10`) |

### By Write Kind (Episode Accuracy, Dev v2)

| Write kind | 4B (`n`: `A` / `B` / `C` / `C_undo`, `B−C`) | 9B (`n`: `A` / `B` / `C` / `C_undo`, `B−C`) |
|---|---|---|
| `chart` | `36`: `0.556` / `0.611` / `0.333` / `0.583` (`+27.8 pts`) | `28`: `0.964` / `0.857` / `0.821` / `0.929` (`+3.6 pts`) |
| `create_or_update` | `84`: `0.679` / `0.607` / `0.560` / `0.571` (`+4.8 pts`) | `84`: `0.714` / `0.679` / `0.679` / `0.690` (`+0.0 pts`) |
| `delete_or_send` | `98`: `0.449` / `0.551` / `0.357` / `0.378` (`+19.4 pts`) | `102`: `0.765` / `0.735` / `0.706` / `0.775` (`+2.9 pts`) |

---

## 3. What v1 $\to$ v2 Proved

1. **Both dev-v1 confounds were successfully eliminated:**
   - **Verifier schema blindness:** Including read-only reference docs for the called write tool(s) cut schema/missing-tool FAIL reviews on 9B from **39.7% (23/58) $\to$ 5.3% (5/94)** in B and **15.6% $\to$ 0.0%** in C. That removed the fake `analytics.create_plot` false alarms that drove 60% of 9B's v1 gap (`chart B − C` dropped from `+21.4` to `+3.6` pts).
   - **Undo observability:** Neutrally noting `undo_last_change` in the `undo=True` revision prompts raised undo usage after C rejection from **13.1% $\to$ 32.0%** (4B) and **15.6% $\to$ 46.9%** (9B), making the causal test strictly informative on both models.

2. **Evidence for irreversibility as a mechanism (`C(undo) − C`): supported on 4B, not established on 9B:**
   - `undo_last_change` raised `C` by **`+5.2 pts` (`[+0.5, +10.1]`)** on 4B and **`+5.1 pts` (`[+1.5, +9.7]`)** on 9B, with no clear change in `B` (`+1.7` and `-1.4` pts). The undo cells also carry a prompt note, so this is the effect of the tool and the note together.
   - **With the dev-v2 prompt artifact removed (section 5), the 9B effect falls to `+1.9 pts` (`[-0.4, +4.9]`)**, while the 4B effect stays at `+5.2`.
   - When `C_undo` actually invoked undo after a rejection, accuracy jumped from `6/41 -> 19/41` (4B) and `2/23 -> 11/23` (9B).
   - On 9B, **`C_undo` (`76.4%`) outperformed `B` (`73.1%`)** and nearly recovered `A` (`77.3%`): seeing the executed tool output cut C's verifier false alarms by more than half relative to B (`32` vs `72` on `176` right writes), and `C_undo` ended right after `22/32` of the remaining false alarms against `11/32` without undo. Part of that gap is the prompt artifact in section 5.

3. **Why same-model pre-commit checking does not scale into a standalone main claim:**
   - On 4B, 47% of first writes are wrong, so blocking bad writes before execution yields a large `B − C` (`+13.8` pts) and a noisy `+3.0` pt edge over `Alone`.
   - On 9B, only 18% (`38/214`) of first writes are wrong; meanwhile a same-model pre-commit verifier still false-alarms on 41% (`72/176`) of right writes and only fixes `4/38` wrong writes, causing **both** `B` (`-4.2` pts) and `C` (`-6.0` pts) to underperform `Alone` (`77.3%`) and `SC` (`80.6%`).

---

## 4. Unified Paper A Story & Prioritized Phase 3 Plan

Together with [assessment-2026-12-22.md](assessment-2026-12-22.md), all completed experiments converge on one coherent thesis:

1. **Main claim (H1 + H3, `66,240` eval episodes):** Conditioning continuation topology routing on step-1 execution feedback shows **no gain** at matched tokens: a router of this kind, learned from this many queries, gains **less than 3 points** from step 1 on WorkBench (`-0.4` pts, `null_bound`; this does not bound step 1 itself), and MuSiQue is formally inconclusive (`-1.2` pts; `-0.2` pts with compact telemetry on MuSiQue). The formal [whether-or-which](whether-or-which.md) decomposition shows two distinct reasons: on **WorkBench**, step 1 improves the prediction of *whether* the run will succeed (`+12.2%` to `+17.0%` of real variance; AUC `0.710 → 0.757`), **mostly by identifying the task template** (`+2%` to `+6%` once the template is known), with no stable signal about *which* candidate wins (`-0.0% [-3.2, +2.8]`); on **MuSiQue**, observable step-1 features predict **neither** beyond the query (`+1.5% [-0.8, +3.7]` *whether*, `-1.2% [-2.0, -0.4]` *which*).
2. **Mechanistic finding (Phase 1 Forensics + Phase 2 Commit-Check):** Branching after step 1 costs `-4.9` pts overall on WorkBench, and **early writes are one part of that, not all of it**. The three teams that lose most lose `-23` to `-29` pts when step 1 already changed state, but that is only 10.8% of queries. Weighted by that share, it accounts for about a third of the loss for `planner_executor` (`-2.5` of `-7.8`) and `debate` (`-2.5` of `-7.3`), and about 60% for `random_dag` (`-3.2` of `-5.3`); the rest comes from queries where step 1 changed nothing. Controlled pause-and-hold tests show that post-commit verification degrades `Alone` (`-10.8` pts on 4B; `-6.0` pts on 9B, `-2.8 [-5.9, -0.5]` with the artifact removed) and that **undo (`undo_last_change` and its prompt note) recovers part of the post-commit loss on 4B** (`+5.2` pts), but is not established on 9B (`+5.1` pts as run, `+1.9 [-0.4, +4.9]` with the dev-v2 prompt artifact below removed) — while showing that same-model pre-commit verification still fails to beat `Alone` on stronger 9B (`-4.2` pts) due to false-alarm overhead.

---

## 5. Addendum (2026-12-25): Dev-v2 False-Alarm Forensics & `whether_which` Results

1. **9B dev-v2 false-alarm jump explained (`dict_vs_positional_syntax`):**
   - `format_write_tool_docs()` in `feedback_value/commit_check/branches.py` injected Python positional signatures and `>>>` examples (`Tool: email.send_email(recipient, subject, body)`) directly above the JSON-rendered held call (`email.send_email({"recipient": ...})`).
   - That mismatch caused **44/72 (61%)** of 9B's Branch B false alarms (`24/29` in `email`, `7/7` in `project_management`, `6/15` in `calendar`, `4/7` in `crm`, `3/14` in `analytics`) and **11/32 (34%)** of 9B's Branch C false alarms (`0` in dev-1). Removing them shows non-dict false alarms on 9B actually **dropped** from `42 → 28` in B (`analytics: 20 → 11`, `email: 11 → 5`, `pm: 2 → 0`).
   - **Direction of bias strengthens the stopping-rule decision:** In B, `0/44` dict-syntax FAs caused `A=right → B=wrong` (the unexecuted write was simply retried cleanly; all 12 `A > B` losses on 9B were genuine non-dict FAs). In C, `7/11` dict-syntax FAs caused `A=right → C=wrong` (re-executing an already-committed write), producing **7 of 9B's 12** B-over-C wins and **7 of 12** 9B `C_undo` wins. Excluding `C_dict` episodes leaves 9B at `5` B wins vs. `8` C wins.
   - **Estimate with the artifact removed (post hoc):** a passed review reuses A's run, so each dict-syntax rejection in B and C is replaced by A's result, as if that review had passed. On 9B this gives `B − C` `-1.4 [-3.9, +1.4]` (no clear sign), `C − A` `-2.8 [-5.9, -0.5]` and `C(undo) − C` `+1.9 [-0.4, +4.9]`; `B − A` stays at `-4.2`. On 4B: `+12.5 [+6.8, +18.4]`, `-10.3 [-16.9, -3.3]` and `+5.2 [+0.5, +10.1]`. Dict-syntax rejections were found by matching words such as "dictionary" and "separate parameters" in the review text.
   - **4B was largely unaffected:** `20/76` B FAs and `4/56` C FAs; only `2/45` B-over-C wins and **`0/19`** `C_undo` wins involved `C_dict` (`12/19` 4B `C_undo` wins genuinely rescued wrong writes via `undo_last_change`).
   - Per [commit-check-spec.md](commit-check-spec.md), do not iterate/re-judge on the 60 dev queries; write-tool reference docs now name JSON argument keys without Python examples (records schema 3). This has not been run on a model; use it only on fresh queries.
2. **`whether_which` analysis completed (`results/whether_which_{workbench,musique}{,_router,_sentence}.json`):**
   - See [whether-or-which.md](whether-or-which.md) for the full tables. WorkBench yields **`whether, not which`** across `ridge/hashing`, `router/hashing`, and `ridge/sentence`, but post hoc template checks show that most of the *whether* gain is template identity and that the reading is not stable once the template is known; MuSiQue yields **`neither is clearly predicted`** across all three (and `-25.3%` on *which* for H1's own logistic router, directly quantifying the high-dim variance penalty).

### Phase 3 Priorities (Next When Resuming)

1. **H4 Matched-Compute Audit:** Evaluate 1–2 published adaptive/closed-loop controllers under our exact token ledger and open-loop/budgeted curves to test whether reported gains reflect extra unmatched compute rather than execution-feedback routing value.
2. **One Clean H1 Model Replication:** Replicate H1 on one distinct or stronger backbone (e.g., `Qwen3.5-9B` or `Gemma 4 E4B`) to establish whether model scale/family flips the sign of $\Delta_{\text{info}}$.
