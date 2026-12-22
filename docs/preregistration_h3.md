# Pre-registration: H3 (Feature & Telemetry Ablations)

Status: **registered on 2026-12-22**, before computing H3 results on the frozen WorkBench and MuSiQue runs. Uses the exact same frozen episodes, CV splits (seeds 0 to 9), per-fold budgets $B^*$, bootstrap groups, and H1 learners/embedders without modifying `feedback_value/analysis/` or `feedback_value/h1/`.

## Context

H1 (`docs/preregistration.md`) was not supported on either benchmark (`null_bound` on WorkBench, $\Delta_{\text{info}} = -0.4$ pts; MuSiQue $\Delta_{\text{info}} = -1.2$ pts). Per `docs/PLAN.md`, H2 ($K=2$ gate) is skipped.

H3 decomposes step 1 on the same frozen runs to answer two questions:
1. **Environment observation vs. agent-internal state:** Does seeing the environment's observation add value over seeing only the agent's own step-1 thought/tool call (`full - no_obs`), or over compact model-internal uncertainty telemetry (`full - uncertainty`)?
2. **Dimensionality / variance check:** Does replacing 515 dimensions of step-1 text with compact uncertainty telemetry (`query_plus_uncertainty`, 14 features) or binary step-1 flags (`query_plus_flags`, 3 features) avoid the overfitting/fallback penalty seen on MuSiQue?

## Feature Sets & Token Charging

Every policy is evaluated out-of-fold on the exact same 10 × 5 CV splits and matched to the exact same per-fold allowance $B^*$ (from unconstrained `pi_ol` on the uncharged outcomes), tuned to $0.97 B^*$.

| Policy | Features | Extra side-call tokens charged | Role |
|---|---|---|---|
| `pi_ol` | `query_features` | none | Open-loop baseline (sets $B^*$) |
| `full` | `step1_features(with_observation=True)` | none | Full H1 $\pi_{\text{CL}}$ (must reproduce H1 identically) |
| `no_obs` | `step1_features(with_observation=False)` | none | Primary H3 ablation (agent thought + tool call, no observation) |
| `uncertainty` | `query_plus_uncertainty` (7 values + 7 missing flags, incl. `p_true`) | `p_true_tokens` | Primary H3 competitor (model-internal uncertainty only) |
| `uncertainty_free` | query + 6 single-pass uncertainty values + 6 missing flags (no `p_true`) | none | Side analysis (zero-extra-token uncertainty) |
| `uncertainty_probe` | query + `uncertainty_features(with_probe=True)` | `p_true_tokens + probe_tokens` | Side analysis (post-observation probe; carries env info) |
| `query_plus_flags` | query + 3 binary step-1 flags (`tool_error`, `state_changed`, `empty_result`) | none | Side analysis (compact env flags without observation text) |

Charging rule: for a policy using side-call token fields $F$, each instance's cost matrix adds $\sum_{f \in F} \text{tokens}(r, f)$ to every candidate during both inner $\lambda$ tuning and outer realized-spend accounting (`spend_ok`: realized mean charged spend $\le$ mean $B^*$).

## Reported Contrasts (Paired Grouped Bootstrap, $B=2000$, seed 0)

Primary H3 contrasts (90% CI and one-sided 95% lower bound):
- `full - no_obs`: marginal value of the environment's observation.
- `full - uncertainty`: full step-1 representation vs. model-internal uncertainty.
- `uncertainty - pi_ol`: whether compact model-internal uncertainty beats query-only routing at matched budget.

Side contrasts:
- `no_obs - pi_ol`, `uncertainty_free - pi_ol`, `uncertainty_probe - uncertainty`, `query_plus_flags - pi_ol`, `query_plus_flags - full`.

All contrasts are reported with default settings (`logistic`, `hashing`) on WorkBench and MuSiQue. Secondary checks (`--embedder sentence`, `--learner gbdt`) are reported beside them without changing conclusions.
