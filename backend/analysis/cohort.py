"""Cohort retention by signup week and variant.

Users are grouped into weekly cohorts by signup week; for each cohort we track
the share still active (any event) in the following weeks. Splitting cohorts by
variant shows whether a treatment's early lift *persists* or decays — the classic
check for novelty effects, where a new feature spikes then fades.
"""

from __future__ import annotations

from .. import db


def cohort_retention(experiment_key: str, max_weeks: int = 6, con=None) -> dict:
    own = con is None
    if own:
        con = db.connect(read_only=True)
    try:
        rows = con.execute(
            """
            WITH first_seen AS (
                SELECT a.user_id, a.variant, u.cohort_week
                FROM assignments a JOIN users u USING (user_id)
                WHERE a.experiment_key = ?
            ),
            activity AS (
                SELECT DISTINCT e.user_id,
                       date_diff('week', f.cohort_week, CAST(e.ts AS DATE)) AS week_offset
                FROM events e JOIN first_seen f USING (user_id)
                WHERE e.experiment_key = ?
            )
            SELECT f.variant, f.cohort_week,
                   a.week_offset,
                   COUNT(DISTINCT f.user_id) AS cohort_size,
                   COUNT(DISTINCT a.user_id) AS retained
            FROM first_seen f
            LEFT JOIN activity a USING (user_id)
            WHERE a.week_offset BETWEEN 0 AND ?
            GROUP BY f.variant, f.cohort_week, a.week_offset
            ORDER BY f.variant, f.cohort_week, a.week_offset
            """,
            [experiment_key, experiment_key, max_weeks],
        ).fetchall()

        # cohort_size above is per (variant,cohort,offset); use the offset=0 size as denominator.
        base: dict[tuple, int] = {}
        for variant, cohort, offset, _size, retained in rows:
            if offset == 0:
                base[(variant, str(cohort))] = retained

        out: dict[str, dict] = {}
        for variant, cohort, offset, _size, retained in rows:
            denom = base.get((variant, str(cohort)), 0) or 1
            out.setdefault(variant, {}).setdefault(str(cohort), {})[int(offset)] = {
                "retained": retained,
                "rate": retained / denom,
            }
        return {"experiment_key": experiment_key, "cohorts": out}
    finally:
        if own:
            con.close()
