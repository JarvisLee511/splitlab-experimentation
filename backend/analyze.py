"""Analysis orchestrator: pull per-user metrics from DuckDB and run the engine.

This is the seam between the data model and the stats engine. It extracts, for a
given experiment, one row per assigned user with their conversion flag, revenue,
and pre-experiment covariate, then runs the full battery: SRM health check,
frequentist tests, Bayesian comparison, CUPED, and (optionally) the sequential
scan over time. The result is a single serializable dict the API and report
layers consume.
"""

from __future__ import annotations

import json

import numpy as np

from . import db
from .stats import bayesian, corrections, cuped, frequentist
from .stats.health import srm_check


def _user_metrics(con, experiment_key: str):
    """One row per assigned user: variant, converted (0/1), revenue, pre_metric."""
    return con.execute(
        """
        SELECT a.variant,
               CASE WHEN ep.user_id IS NOT NULL THEN 1 ELSE 0 END AS converted,
               COALESCE(rev.revenue, 0.0) AS revenue,
               u.pre_metric
        FROM assignments a
        JOIN users u ON u.user_id = a.user_id
        LEFT JOIN (
            SELECT DISTINCT user_id FROM events
            WHERE experiment_key = ? AND event_type = 'purchase'
        ) ep ON ep.user_id = a.user_id
        LEFT JOIN (
            SELECT user_id, SUM(revenue) AS revenue FROM events
            WHERE experiment_key = ? GROUP BY user_id
        ) rev ON rev.user_id = a.user_id
        WHERE a.experiment_key = ?
        """,
        [experiment_key, experiment_key, experiment_key],
    ).df()


def analyze(experiment_key: str, alpha: float = 0.05, con=None) -> dict:
    """Run the full analysis battery for an experiment."""
    own = con is None
    if own:
        con = db.connect(read_only=True)
    try:
        cfg = con.execute(
            "SELECT name, hypothesis, primary_metric, guardrail_metrics, variants, traffic "
            "FROM experiments WHERE experiment_key = ?",
            [experiment_key],
        ).fetchone()
        if cfg is None:
            raise ValueError(f"experiment '{experiment_key}' not found")
        name, hypothesis, primary_metric, guardrail_json, variants_json, traffic_json = cfg
        traffic = json.loads(traffic_json)

        df = _user_metrics(con, experiment_key)
        c = df[df.variant == "control"]
        t = df[df.variant == "treatment"]

        # --- health: SRM first; if it fails, the rest is untrustworthy --------
        counts = {"control": len(c), "treatment": len(t)}
        srm = srm_check(counts, traffic)

        # --- frequentist: conversion (proportion) + revenue (t-test) ----------
        conv = frequentist.two_proportion_ztest(c.converted.values, t.converted.values, alpha, "conversion")
        rev = frequentist.welch_ttest(c.revenue.values, t.revenue.values, alpha, "revenue_per_user")

        # --- CUPED on revenue using pre_metric as covariate -------------------
        cuped_res = cuped.cuped_adjust(
            c.revenue.values, c.pre_metric.values, t.revenue.values, t.pre_metric.values, alpha
        )

        # --- Bayesian on conversion ------------------------------------------
        bayes = bayesian.beta_binomial(
            int(c.converted.sum()), len(c), int(t.converted.sum()), len(t)
        )

        # --- multiple-testing correction across the read-out metrics ---------
        metric_ps = {"conversion": conv.p_value, "revenue_per_user": rev.p_value}
        bh = corrections.benjamini_hochberg(list(metric_ps.values()), alpha)

        return {
            "experiment_key": experiment_key,
            "name": name,
            "hypothesis": hypothesis,
            "primary_metric": primary_metric,
            "guardrail_metrics": json.loads(guardrail_json) if guardrail_json else [],
            "n": {"control": len(c), "treatment": len(t)},
            "health": {"srm": srm.__dict__},
            "frequentist": {"conversion": conv.as_dict(), "revenue_per_user": rev.as_dict()},
            "cuped": {
                "theta": cuped_res.theta,
                "correlation": cuped_res.correlation,
                "variance_reduction": cuped_res.variance_reduction,
                "unadjusted": cuped_res.unadjusted.as_dict(),
                "adjusted": cuped_res.adjusted.as_dict(),
            },
            "bayesian": bayes.__dict__,
            "multiple_testing": {"metrics": list(metric_ps), **bh},
        }
    finally:
        if own:
            con.close()


def sequential_over_time(experiment_key: str, n_looks: int = 20, tau2: float = 1e-4, alpha: float = 0.05, con=None) -> dict:
    """Replay the experiment in assignment-time order and run the mSPRT at each look.

    Returns the always-valid p-value and confidence-sequence bounds at ``n_looks``
    evenly spaced points, so the dashboard can show when the decision could have
    been made — the whole point of sequential testing.
    """
    from .stats import sequential

    own = con is None
    if own:
        con = db.connect(read_only=True)
    try:
        df = con.execute(
            """
            SELECT a.variant, a.assigned_ts,
                   CASE WHEN ep.user_id IS NOT NULL THEN 1 ELSE 0 END AS converted
            FROM assignments a
            LEFT JOIN (
                SELECT DISTINCT user_id FROM events
                WHERE experiment_key = ? AND event_type = 'purchase'
            ) ep ON ep.user_id = a.user_id
            WHERE a.experiment_key = ?
            ORDER BY a.assigned_ts
            """,
            [experiment_key, experiment_key],
        ).df()

        is_c = (df.variant == "control").values
        is_t = ~is_c
        conv = df.converted.values.astype(bool)
        cum_c, cum_t = np.cumsum(is_c), np.cumsum(is_t)
        cum_sc, cum_st = np.cumsum(conv & is_c), np.cumsum(conv & is_t)
        idx = np.linspace(len(df) // n_looks, len(df), n_looks, dtype=int) - 1

        scan = sequential.sequential_scan(
            cum_c[idx], cum_sc[idx], cum_t[idx], cum_st[idx], tau2=tau2, alpha=alpha
        )
        looks = []
        for k, r in enumerate(scan):
            looks.append({
                "look": k + 1,
                "n": int(cum_c[idx][k] + cum_t[idx][k]),
                "ts": str(df.assigned_ts.values[idx[k]]),
                "delta": r.delta, "p_value": r.p_value,
                "ci_low": r.ci_low, "ci_high": r.ci_high, "reject": r.reject,
            })
        first_reject = next((l["look"] for l in looks if l["reject"]), None)
        return {"experiment_key": experiment_key, "tau2": tau2, "first_reject_look": first_reject, "looks": looks}
    finally:
        if own:
            con.close()


if __name__ == "__main__":
    import sys
    key = sys.argv[1] if len(sys.argv) > 1 else "checkout_button_v2"
    print(json.dumps(analyze(key), indent=2, default=str))
