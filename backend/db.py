"""DuckDB connection + schema for SplitLab.

The data model is deliberately small but realistic for a product-analytics
experimentation platform:

    users        one row per user, with segment attributes and a *pre-period*
                 covariate that CUPED uses for variance reduction.
    experiments  the experiment registry (config: hypothesis, metrics, variants,
                 traffic split, status).
    assignments  sticky variant assignment: (experiment_key, user_id) -> variant.
    events       the raw event stream (exposure/view/click/add_to_cart/purchase)
                 tagged with the variant the user was exposed under.

Everything downstream (assignment, stats, funnels, cohorts) reads from these
four tables, so the schema is the contract for the whole platform.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb

# Single database file lives under data/ next to the simulator output.
DB_PATH = Path(os.environ.get("SPLITLAB_DB", Path(__file__).resolve().parents[1] / "data" / "splitlab.duckdb"))

# The funnel steps, in order. Downstream analysis relies on this ordering.
FUNNEL_STEPS = ["exposure", "view", "click", "add_to_cart", "purchase"]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id      BIGINT PRIMARY KEY,
    signup_ts    TIMESTAMP,
    cohort_week  DATE,          -- Monday of signup week, for cohort retention
    device       VARCHAR,       -- ios / android / web
    country      VARCHAR,       -- US / GB / DE / ...
    -- Pre-experiment per-user metric (e.g. prior-period revenue). CUPED uses
    -- this as a covariate to shrink the variance of the treatment estimate.
    pre_metric   DOUBLE
);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_key    VARCHAR PRIMARY KEY,
    name              VARCHAR,
    hypothesis        VARCHAR,
    unit              VARCHAR DEFAULT 'user',   -- randomization unit
    primary_metric    VARCHAR,                  -- e.g. 'conversion', 'revenue_per_user'
    guardrail_metrics VARCHAR,                  -- JSON array of metric names
    variants          VARCHAR,                  -- JSON array, e.g. ["control","treatment"]
    traffic           VARCHAR,                  -- JSON object of variant -> weight
    salt              VARCHAR,                  -- hashing salt for deterministic bucketing
    status            VARCHAR DEFAULT 'running',-- draft / running / stopped
    start_ts          TIMESTAMP,
    end_ts            TIMESTAMP,
    created_ts        TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS assignments (
    experiment_key VARCHAR,
    user_id        BIGINT,
    variant        VARCHAR,
    assigned_ts    TIMESTAMP,
    PRIMARY KEY (experiment_key, user_id)   -- sticky: one variant per user per experiment
);

CREATE SEQUENCE IF NOT EXISTS events_id_seq START 1;

CREATE TABLE IF NOT EXISTS events (
    event_id       BIGINT DEFAULT nextval('events_id_seq') PRIMARY KEY,
    experiment_key VARCHAR,
    user_id        BIGINT,
    variant        VARCHAR,
    ts             TIMESTAMP,
    event_type     VARCHAR,   -- one of FUNNEL_STEPS
    revenue        DOUBLE DEFAULT 0.0,
    session_id     VARCHAR
);

CREATE INDEX IF NOT EXISTS idx_events_exp ON events(experiment_key);
CREATE INDEX IF NOT EXISTS idx_assign_exp ON assignments(experiment_key);
"""


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open (and if needed create) the SplitLab database, ensuring the schema exists."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH), read_only=read_only)
    if not read_only:
        con.execute(SCHEMA_SQL)
    return con


def reset() -> None:
    """Drop every table and recreate an empty schema (used by the simulator)."""
    con = duckdb.connect(str(DB_PATH))
    for tbl in ("events", "assignments", "experiments", "users"):
        con.execute(f"DROP TABLE IF EXISTS {tbl}")
    con.execute("DROP SEQUENCE IF EXISTS events_id_seq")
    con.execute(SCHEMA_SQL)
    con.close()


if __name__ == "__main__":
    con = connect()
    tables = con.execute("SHOW TABLES").fetchall()
    print(f"SplitLab DB at {DB_PATH}")
    print("Tables:", ", ".join(t[0] for t in tables))
    con.close()
