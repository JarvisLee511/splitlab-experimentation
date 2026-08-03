"""Sequential testing via the mixture SPRT (mSPRT).

Classic fixed-horizon tests are only valid if you look *once*, at a pre-committed
sample size. In practice everyone peeks at the dashboard daily — and peeking at a
fixed-horizon p-value inflates the false-positive rate badly. The mSPRT (Johari
et al., 2017; the basis of Optimizely's Stats Engine) gives *always-valid*
p-values and *confidence sequences*: you may stop and decide at any moment, after
any number of looks, and the type-I error is still controlled.

For an estimated effect Δ̂ with estimator variance V and a Normal(0, τ²) mixing
prior over the true effect, the mixture likelihood ratio against H0: Δ = μ0 is

    Λ(μ0) = sqrt(V / (V + τ²)) · exp( (Δ̂ − μ0)² · τ² / (2·V·(V + τ²)) )

The always-valid p-value for H0: Δ = 0 is min(1, 1/Λ(0)) tracked as a running
minimum. Inverting Λ(μ0) ≤ 1/α gives a closed-form confidence sequence, which —
unlike a fixed-horizon CI — is valid at every look simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SequentialResult:
    delta: float
    p_value: float           # always-valid p-value at this look
    ci_low: float            # confidence-sequence bounds on the absolute effect
    ci_high: float
    reject: bool
    tau2: float


def msprt(delta: float, var: float, tau2: float, alpha: float = 0.05) -> SequentialResult:
    """Always-valid p-value and confidence sequence for one look.

    delta : estimated absolute effect (treatment - control)
    var   : variance of that estimate at the current sample size
    tau2  : mixing-prior variance (effect scale you want most power around)
    """
    if var <= 0:
        return SequentialResult(delta, 1.0, -np.inf, np.inf, False, tau2)

    shrink = var / (var + tau2)
    log_lr0 = 0.5 * np.log(shrink) + (delta ** 2) * tau2 / (2 * var * (var + tau2))
    p_value = float(min(1.0, np.exp(-log_lr0)))

    # Confidence sequence: {μ0 : Λ(μ0) <= 1/alpha}  =>  (Δ̂-μ0)^2 <= A * rhs.
    A = 2 * var * (var + tau2) / tau2
    rhs = np.log(1.0 / alpha) + 0.5 * np.log(shrink)
    if rhs <= 0:
        ci_low, ci_high = -np.inf, np.inf
    else:
        radius = np.sqrt(A * rhs)
        ci_low, ci_high = delta - radius, delta + radius

    return SequentialResult(
        delta=float(delta), p_value=p_value,
        ci_low=float(ci_low), ci_high=float(ci_high),
        reject=bool(p_value < alpha), tau2=float(tau2),
    )


def sequential_scan(
    n_c: np.ndarray, s_c: np.ndarray, n_t: np.ndarray, s_t: np.ndarray,
    tau2: float, alpha: float = 0.05,
) -> list[SequentialResult]:
    """Run the mSPRT across a series of interim looks for a proportion metric.

    Each element of the arrays is the *cumulative* (count, successes) for an arm
    at that look. Returns the sequential result at every look; the running-min
    p-value means once ``reject`` is True it stays True.
    """
    results: list[SequentialResult] = []
    running_min_p = 1.0
    for i in range(len(n_c)):
        p_c = s_c[i] / n_c[i] if n_c[i] else 0.0
        p_t = s_t[i] / n_t[i] if n_t[i] else 0.0
        delta = p_t - p_c
        var = (p_c * (1 - p_c) / n_c[i] if n_c[i] else 0.0) + (p_t * (1 - p_t) / n_t[i] if n_t[i] else 0.0)
        r = msprt(delta, var, tau2, alpha)
        running_min_p = min(running_min_p, r.p_value)
        r.p_value = running_min_p
        r.reject = running_min_p < alpha
        results.append(r)
    return results
