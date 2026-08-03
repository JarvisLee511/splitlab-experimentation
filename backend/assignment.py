"""Deterministic variant assignment (the bucketing core).

Both the offline simulator and the live serving API use these pure functions so
the platform is honest: the historical data was bucketed with the exact same
logic the API would use to bucket a live user.

Bucketing is deterministic in (salt, unit_id): the same user always lands in the
same bucket for a given experiment, which is what makes assignment *sticky*
without needing to store every decision. The salt is per-experiment so a user's
bucket is independent across experiments (no cross-experiment correlation).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Sequence

N_BUCKETS = 10_000


def hash_bucket(unit_id: object, salt: str, n_buckets: int = N_BUCKETS) -> int:
    """Map (salt, unit_id) to a stable integer bucket in [0, n_buckets)."""
    digest = hashlib.md5(f"{salt}:{unit_id}".encode()).hexdigest()
    return int(digest[:8], 16) % n_buckets


def assign_variant(
    unit_id: object,
    salt: str,
    variants: Sequence[str],
    weights: Sequence[float] | None = None,
) -> str:
    """Deterministically assign a unit to a variant given traffic weights.

    weights aligns with variants and need not sum to exactly 1 (it is normalized).
    A unit whose bucket falls outside the allocated traffic is still assigned to
    the last variant; callers that want holdouts should model that as a variant.
    """
    if weights is None:
        weights = [1.0] * len(variants)
    total = float(sum(weights))
    frac = hash_bucket(unit_id, salt) / N_BUCKETS
    cumulative = 0.0
    for variant, weight in zip(variants, weights):
        cumulative += weight / total
        if frac < cumulative:
            return variant
    return variants[-1]


# --- serving layer ----------------------------------------------------------
# The functions above are pure; the ones below are the live "assignment service"
# that a product backend would call. They read experiment config from the DB,
# honour sticky assignment, and record the decision.

def serve(con, experiment_key: str, unit_id: object) -> str | None:
    """Return the variant a unit should see for a running experiment.

    Returns ``None`` when the experiment is missing or not running (the caller
    should then show the default/off experience). Assignment is sticky: the
    first decision for a unit is persisted and reused on every later call.
    """
    row = con.execute(
        "SELECT variants, traffic, salt, status FROM experiments WHERE experiment_key = ?",
        [experiment_key],
    ).fetchone()
    if row is None:
        return None
    variants_json, traffic_json, salt, status = row
    if status != "running":
        return None

    existing = con.execute(
        "SELECT variant FROM assignments WHERE experiment_key = ? AND user_id = ?",
        [experiment_key, unit_id],
    ).fetchone()
    if existing is not None:
        return existing[0]

    variants = json.loads(variants_json)
    traffic = json.loads(traffic_json) if traffic_json else None
    weights = [traffic.get(v, 0.0) for v in variants] if traffic else None
    variant = assign_variant(unit_id, salt, variants, weights)

    con.execute(
        "INSERT INTO assignments VALUES (?, ?, ?, ?)",
        [experiment_key, unit_id, variant, datetime.utcnow().isoformat()],
    )
    return variant


def is_enabled(con, experiment_key: str, unit_id: object, on_variant: str = "treatment") -> bool:
    """Feature-flag convenience: is this unit in the 'on' variant?"""
    return serve(con, experiment_key, unit_id) == on_variant
