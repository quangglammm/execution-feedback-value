"""Step 6: the H1 decision rule, exactly as written in the H1 file.

    supported            one-sided 95% lower bound > 0 (and pi_CL stayed within the token allowance)
    practically useful   point estimate >= 3 points
    null that is a bound 90% CI inside +-3 points AND the positive control passed
    otherwise            inconclusive

Accuracies are fractions, so "3 points" is 0.03.
"""

from __future__ import annotations

MARGIN = 0.03


def decide(delta: dict, spend_ok: bool, control_passed: bool | None, margin: float = MARGIN) -> dict:
    """Apply the rule to a bootstrap summary (see bootstrap_mean).

    control_passed is None when no positive control was run; that can never certify a null.
    """
    lo, hi = delta["ci90"]
    supported = bool(delta["lower95_one_sided"] > 0 and spend_ok)
    meaningful = bool(delta["point"] >= margin)
    null_bound = bool(lo > -margin and hi < margin and control_passed is True)
    if supported:
        verdict = "supported"
    elif null_bound:
        verdict = "null_bound"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict,
        "supported": supported,
        "practically_meaningful": meaningful,
        "null_bound": null_bound,
        "spend_ok": bool(spend_ok),
        "control_passed": control_passed,
        "margin": margin,
    }
