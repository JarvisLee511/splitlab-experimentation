"""Frequentist inference: two-proportion z-test, Welch t-test, power/MDE.

These are the workhorses of A/B testing. Everything returns a small dataclass so
the API and report layers get a uniform, serializable result shape:
estimate, confidence interval, p-value, and a plain-language significance flag.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    metric: str
    test: str
    control_mean: float
    treatment_mean: float
    abs_effect: float            # treatment - control
    rel_effect: float            # (treatment - control) / control
    ci_low: float                # CI on the absolute effect
    ci_high: float
    p_value: float
    significant: bool
    n_control: int
    n_treatment: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def two_proportion_ztest(
    control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05, metric: str = "conversion"
) -> TestResult:
    """Two-sided two-proportion z-test on binary (0/1) outcomes.

    CI on the absolute difference uses the unpooled standard error; the p-value
    uses the pooled SE (standard practice — pooled under H0, unpooled for the CI).
    """
    control = np.asarray(control, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    n_c, n_t = control.size, treatment.size
    p_c, p_t = control.mean(), treatment.mean()
    diff = p_t - p_c

    p_pool = (control.sum() + treatment.sum()) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = diff / se_pool if se_pool > 0 else 0.0
    p_value = 2 * stats.norm.sf(abs(z))

    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    zc = stats.norm.ppf(1 - alpha / 2)
    ci_low, ci_high = diff - zc * se_unpooled, diff + zc * se_unpooled

    return TestResult(
        metric=metric, test="two_proportion_ztest",
        control_mean=float(p_c), treatment_mean=float(p_t),
        abs_effect=float(diff), rel_effect=float(diff / p_c) if p_c else 0.0,
        ci_low=float(ci_low), ci_high=float(ci_high),
        p_value=float(p_value), significant=bool(p_value < alpha),
        n_control=n_c, n_treatment=n_t,
    )


def welch_ttest(
    control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05, metric: str = "revenue_per_user"
) -> TestResult:
    """Welch's two-sample t-test (unequal variances) for a continuous metric."""
    control = np.asarray(control, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    n_c, n_t = control.size, treatment.size
    m_c, m_t = control.mean(), treatment.mean()
    diff = m_t - m_c

    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)
    se = np.sqrt(control.var(ddof=1) / n_c + treatment.var(ddof=1) / n_t)
    # Welch–Satterthwaite degrees of freedom for the CI.
    vc, vt = control.var(ddof=1) / n_c, treatment.var(ddof=1) / n_t
    dof = (vc + vt) ** 2 / (vc**2 / (n_c - 1) + vt**2 / (n_t - 1))
    tc = stats.t.ppf(1 - alpha / 2, dof)
    ci_low, ci_high = diff - tc * se, diff + tc * se

    return TestResult(
        metric=metric, test="welch_ttest",
        control_mean=float(m_c), treatment_mean=float(m_t),
        abs_effect=float(diff), rel_effect=float(diff / m_c) if m_c else 0.0,
        ci_low=float(ci_low), ci_high=float(ci_high),
        p_value=float(p_value), significant=bool(p_value < alpha),
        n_control=n_c, n_treatment=n_t,
    )


def sample_size_proportion(
    baseline: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Required sample size *per arm* to detect an absolute lift ``mde_abs``.

    Uses the standard normal-approximation formula for two proportions.
    """
    p1 = baseline
    p2 = baseline + mde_abs
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    n = (z_alpha * np.sqrt(2 * pbar * (1 - pbar)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (mde_abs ** 2)
    return int(np.ceil(n))


def mde_proportion(
    baseline: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest absolute lift detectable with ``n_per_arm`` units at given power."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    se = np.sqrt(2 * baseline * (1 - baseline) / n_per_arm)
    return float((z_alpha + z_beta) * se)
