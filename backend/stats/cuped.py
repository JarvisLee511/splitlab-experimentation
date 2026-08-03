"""CUPED — Controlled-experiment Using Pre-Experiment Data (Deng et al., 2013).

Idea: a user's pre-experiment metric X is correlated with their in-experiment
metric Y but is *unaffected* by the treatment (it happened before). So we can
subtract off the part of Y explained by X without biasing the treatment effect,
which shrinks the variance and tightens the confidence interval — often cutting
the required sample size substantially.

    Y_adjusted = Y - theta * (X - mean(X)),   theta = cov(X, Y) / var(X)

theta is estimated pooled across both arms. The adjusted metric has the same
expected treatment effect but lower variance; the variance reduction is
approximately the squared pre/post correlation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .frequentist import TestResult, welch_ttest


@dataclass
class CUPEDResult:
    theta: float
    correlation: float          # corr(pre, post), pooled
    variance_reduction: float   # fraction of variance removed (~ corr^2)
    unadjusted: TestResult
    adjusted: TestResult


def cuped_adjust(
    y_control: np.ndarray, x_control: np.ndarray,
    y_treatment: np.ndarray, x_treatment: np.ndarray,
    alpha: float = 0.05, metric: str = "revenue_per_user",
) -> CUPEDResult:
    """Apply CUPED using pre-experiment covariate X, then re-run the t-test.

    Returns both the unadjusted and CUPED-adjusted test results so callers can
    show the variance reduction the covariate bought.
    """
    y_control = np.asarray(y_control, dtype=float)
    x_control = np.asarray(x_control, dtype=float)
    y_treatment = np.asarray(y_treatment, dtype=float)
    x_treatment = np.asarray(x_treatment, dtype=float)

    y_all = np.concatenate([y_control, y_treatment])
    x_all = np.concatenate([x_control, x_treatment])
    var_x = x_all.var(ddof=1)
    theta = np.cov(x_all, y_all, ddof=1)[0, 1] / var_x if var_x > 0 else 0.0
    corr = float(np.corrcoef(x_all, y_all)[0, 1]) if var_x > 0 else 0.0

    x_mean = x_all.mean()
    yc_adj = y_control - theta * (x_control - x_mean)
    yt_adj = y_treatment - theta * (x_treatment - x_mean)

    unadjusted = welch_ttest(y_control, y_treatment, alpha=alpha, metric=metric)
    adjusted = welch_ttest(yc_adj, yt_adj, alpha=alpha, metric=metric + "_cuped")

    var_before = y_all.var(ddof=1)
    var_after = np.concatenate([yc_adj, yt_adj]).var(ddof=1)
    var_reduction = 1 - var_after / var_before if var_before > 0 else 0.0

    return CUPEDResult(
        theta=float(theta), correlation=corr,
        variance_reduction=float(var_reduction),
        unadjusted=unadjusted, adjusted=adjusted,
    )
