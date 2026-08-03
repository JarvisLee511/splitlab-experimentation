"""Funnel analysis: step-by-step conversion by variant.

For each variant we report how many users reached each funnel step and the
step-to-step conversion rate. Comparing the *shape* of the funnel across arms
localizes where a treatment helped or hurt — a lift in the final step with a
flat top of funnel is a very different story from a top-of-funnel change.
"""

from __future__ import annotations

from .. import db

STEPS = ["exposure", "view", "click", "add_to_cart", "purchase"]


def funnel(experiment_key: str, con=None) -> dict:
    own = con is None
    if own:
        con = db.connect(read_only=True)
    try:
        # Count distinct users reaching each step, per variant.
        rows = con.execute(
            """
            SELECT variant, event_type, COUNT(DISTINCT user_id) AS users
            FROM events
            WHERE experiment_key = ?
            GROUP BY variant, event_type
            """,
            [experiment_key],
        ).fetchall()

        by_variant: dict[str, dict[str, int]] = {}
        for variant, step, users in rows:
            by_variant.setdefault(variant, {})[step] = users

        out: dict[str, list[dict]] = {}
        for variant, counts in by_variant.items():
            top = counts.get("exposure", 0) or 1
            steps = []
            prev = None
            for step in STEPS:
                n = counts.get(step, 0)
                steps.append({
                    "step": step,
                    "users": n,
                    "pct_of_top": n / top,                       # overall funnel retention
                    "step_conversion": (n / prev) if prev else 1.0,  # vs previous step
                })
                prev = n
            out[variant] = steps
        return {"experiment_key": experiment_key, "funnel": out}
    finally:
        if own:
            con.close()
