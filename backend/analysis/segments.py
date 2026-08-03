"""Segment breakdown of the primary metric.

Reports conversion by variant *within* each level of a segment (device,
country, ...). Two uses: (1) find heterogeneous treatment effects (does the
button help on mobile but not web?), and (2) guard against Simpson's paradox,
where an aggregate result reverses inside segments because the arms aren't
balanced on that segment. Segment reads are exploratory, so their p-values
should be treated with a multiple-testing correction (see stats.corrections).
"""

from __future__ import annotations

from .. import db

ALLOWED = {"device", "country"}


def segment_breakdown(experiment_key: str, dimension: str = "device", con=None) -> dict:
    if dimension not in ALLOWED:
        raise ValueError(f"dimension must be one of {sorted(ALLOWED)}")
    own = con is None
    if own:
        con = db.connect(read_only=True)
    try:
        rows = con.execute(
            f"""
            WITH conv AS (
                SELECT DISTINCT user_id FROM events
                WHERE experiment_key = ? AND event_type = 'purchase'
            )
            SELECT u.{dimension} AS segment, a.variant,
                   COUNT(*) AS n,
                   SUM(CASE WHEN c.user_id IS NOT NULL THEN 1 ELSE 0 END) AS conversions
            FROM assignments a
            JOIN users u USING (user_id)
            LEFT JOIN conv c ON c.user_id = a.user_id
            WHERE a.experiment_key = ?
            GROUP BY u.{dimension}, a.variant
            ORDER BY segment, a.variant
            """,
            [experiment_key, experiment_key],
        ).fetchall()

        out: dict[str, dict] = {}
        for segment, variant, n, conversions in rows:
            out.setdefault(segment, {})[variant] = {
                "n": n, "conversions": conversions,
                "rate": conversions / n if n else 0.0,
            }
        # attach the within-segment absolute lift where both arms are present
        for segment, arms in out.items():
            if "control" in arms and "treatment" in arms:
                arms["abs_lift"] = arms["treatment"]["rate"] - arms["control"]["rate"]
        return {"experiment_key": experiment_key, "dimension": dimension, "segments": out}
    finally:
        if own:
            con.close()
