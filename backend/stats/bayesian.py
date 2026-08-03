"""Bayesian A/B analysis for a binary (conversion) metric.

With a Beta(alpha, beta) prior on each arm's conversion rate and Binomial data,
the posterior is conjugate: Beta(alpha + successes, beta + failures). From the
two posteriors we answer the questions stakeholders actually ask:

    * P(treatment > control)          -- probability treatment is better
    * expected loss of shipping       -- risk if we're wrong, in the metric's units
    * credible interval on the lift   -- a *probability* statement, unlike a CI

We use a weak uniform prior Beta(1, 1) by default and Monte Carlo sampling from
the posteriors (exact enough at 200k draws, and trivial to extend to revenue).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BayesResult:
    control_rate: float
    treatment_rate: float
    prob_treatment_better: float
    expected_uplift: float          # posterior mean of (treat - control)
    lift_ci_low: float              # 95% credible interval on absolute lift
    lift_ci_high: float
    expected_loss_ship: float       # E[loss] if we ship treatment but it's worse
    expected_loss_keep: float       # E[loss] if we keep control but treatment is better


def beta_binomial(
    conv_control: int, n_control: int,
    conv_treatment: int, n_treatment: int,
    prior_alpha: float = 1.0, prior_beta: float = 1.0,
    n_samples: int = 200_000, cred_mass: float = 0.95, seed: int = 0,
) -> BayesResult:
    """Posterior comparison of two conversion rates under Beta-Binomial conjugacy."""
    rng = np.random.default_rng(seed)
    post_c = rng.beta(prior_alpha + conv_control, prior_beta + n_control - conv_control, n_samples)
    post_t = rng.beta(prior_alpha + conv_treatment, prior_beta + n_treatment - conv_treatment, n_samples)

    diff = post_t - post_c
    prob_better = float(np.mean(post_t > post_c))
    tail = (1 - cred_mass) / 2
    ci_low, ci_high = np.quantile(diff, [tail, 1 - tail])

    # Expected loss = average regret under each decision (Chris Stucchio's framing).
    loss_ship = float(np.mean(np.maximum(post_c - post_t, 0.0)))   # ship treatment, it's worse
    loss_keep = float(np.mean(np.maximum(post_t - post_c, 0.0)))   # keep control, treatment better

    return BayesResult(
        control_rate=float(post_c.mean()),
        treatment_rate=float(post_t.mean()),
        prob_treatment_better=prob_better,
        expected_uplift=float(diff.mean()),
        lift_ci_low=float(ci_low), lift_ci_high=float(ci_high),
        expected_loss_ship=loss_ship, expected_loss_keep=loss_keep,
    )
