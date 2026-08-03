"""Multiple-comparison corrections.

Every extra metric or variant you test is another chance for a false positive.
If an experiment reads 10 metrics at alpha=0.05, the chance of at least one
spurious "win" is ~40%. Guardrail dashboards and multi-metric readouts must
correct for this. We provide the two standard families:

    * Bonferroni / Holm  -- control the family-wise error rate (FWER): the
      probability of *any* false positive. Conservative; use for guardrails.
    * Benjamini-Hochberg  -- control the false discovery rate (FDR): the expected
      fraction of false positives among the wins. More powerful; use for
      exploratory metric scans.
"""

from __future__ import annotations

import numpy as np


def bonferroni(p_values: list[float], alpha: float = 0.05) -> dict:
    m = len(p_values)
    adjusted = [min(1.0, p * m) for p in p_values]
    return {
        "method": "bonferroni",
        "adjusted": adjusted,
        "reject": [a < alpha for a in adjusted],
        "threshold": alpha / m if m else alpha,
    }


def holm(p_values: list[float], alpha: float = 0.05) -> dict:
    """Holm step-down FWER control — uniformly more powerful than Bonferroni."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)  # enforce monotonicity
        adjusted[idx] = running_max
    return {
        "method": "holm",
        "adjusted": adjusted,
        "reject": [a < alpha for a in adjusted],
    }


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> dict:
    """Benjamini-Hochberg FDR control."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = [0.0] * m
    running_min = 1.0
    # step-up: iterate from largest p to smallest
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, p_values[idx] * m / (rank + 1))
        running_min = min(running_min, val)
        adjusted[idx] = running_min
    return {
        "method": "benjamini_hochberg",
        "adjusted": adjusted,
        "reject": [a < alpha for a in adjusted],
    }
