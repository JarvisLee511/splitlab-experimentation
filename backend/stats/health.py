"""Experiment health checks that must pass *before* anyone reads the results.

Sample Ratio Mismatch (SRM) is the single most important trust check in online
experimentation: if the observed split between arms differs from the intended
split by more than chance, the randomization or logging is broken and every
downstream number is untrustworthy — no matter how significant it looks.

We test the observed arm counts against the intended traffic split with a
chi-square goodness-of-fit test. Following industry practice (e.g. Microsoft's
ExP), we use a very strict threshold (alpha = 0.001): SRM is rare, so a small
p-value is strong evidence of a real bug rather than noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scipy import stats

SRM_ALPHA = 0.001


@dataclass
class SRMResult:
    passed: bool
    p_value: float
    chi_square: float
    observed: dict[str, int]
    expected: dict[str, float]
    message: str = ""


def srm_check(observed: dict[str, int], weights: dict[str, float], alpha: float = SRM_ALPHA) -> SRMResult:
    """Chi-square goodness-of-fit test for sample ratio mismatch.

    observed: variant -> unit count actually assigned.
    weights:  variant -> intended traffic weight (need not be normalized).
    """
    variants = list(observed.keys())
    obs = [observed[v] for v in variants]
    total = sum(obs)
    weight_total = sum(weights.get(v, 0.0) for v in variants)
    if total == 0 or weight_total == 0:
        return SRMResult(True, 1.0, 0.0, observed, {v: 0.0 for v in variants}, "no data")

    expected = {v: total * weights.get(v, 0.0) / weight_total for v in variants}
    exp = [expected[v] for v in variants]
    chi2, p_value = stats.chisquare(f_obs=obs, f_exp=exp)

    passed = p_value >= alpha
    if passed:
        msg = f"OK — observed split consistent with intended (p={p_value:.3f})."
    else:
        msg = (f"SRM DETECTED (p={p_value:.2e} < {alpha}). The observed split "
               f"deviates from intended; investigate randomization/logging before "
               f"trusting results.")
    return SRMResult(bool(passed), float(p_value), float(chi2), observed, expected, msg)
