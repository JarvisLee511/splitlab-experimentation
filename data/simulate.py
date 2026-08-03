"""Event-stream simulator with an *injectable known effect*.

This is the demo centrepiece. We generate a realistic e-commerce funnel
(exposure -> view -> click -> add_to_cart -> purchase) for a population of users,
randomize them into variants with the platform's real bucketing logic, and apply
a *known* treatment effect on the purchase step for the treatment arm.

Because we know the true effect, Phase 5 can prove two things about the stats
engine that no amount of eloquence can fake:

    * under a true effect of zero (an A/A test), the false-positive rate matches
      the nominal alpha, and
    * under a known non-zero effect, the engine recovers it (the confidence
      interval covers the true lift) with the expected statistical power.

Design notes
------------
* Each user has a latent "quality" q ~ N(0,1). q drives every funnel step *and*
  the pre-experiment covariate ``pre_metric``. That shared dependence is exactly
  the pre/post correlation CUPED exploits to shrink variance (Phase 3).
* The treatment effect is injected as an additive shift on the *purchase* step's
  logit. Only that step differs between arms, which makes the ground-truth
  average treatment effect on overall conversion computable in closed form.
* Ground truth is written to a ``ground_truth`` table so validation can read it
  back and compare against the engine's estimate.

Usage
-----
    py data/simulate.py --users 40000 --effect 0.25       # A/B with a real lift
    py data/simulate.py --users 40000 --effect 0.0        # A/A (null) test
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import db
from backend.assignment import assign_variant

# --- funnel model -----------------------------------------------------------
# Baseline logits for each conditional step P(step | previous step reached).
# Chosen so the end-to-end control conversion is a realistic single-digit %.
BASE_LOGIT = {
    "view": 0.9,        # ~71% of exposed users view
    "click": -0.2,      # ~45% of viewers click
    "add_to_cart": -0.8,  # ~31% of clickers add to cart
    "purchase": -0.5,   # ~38% of carts purchase  -> ~3.8% overall conversion
}
# How strongly latent quality q moves each step (log-odds per unit q).
Q_WEIGHT = {"view": 0.5, "click": 0.6, "add_to_cart": 0.7, "purchase": 0.8}

DEVICES = ["ios", "android", "web"]
DEVICE_P = [0.35, 0.40, 0.25]
DEVICE_LOGIT = {"ios": 0.25, "android": 0.0, "web": -0.20}  # ios users convert a bit better

COUNTRIES = ["US", "GB", "DE", "CA", "AU"]
COUNTRY_P = [0.45, 0.15, 0.15, 0.15, 0.10]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _step_prob(step: str, q: np.ndarray, device_logit: np.ndarray) -> np.ndarray:
    return _sigmoid(BASE_LOGIT[step] + Q_WEIGHT[step] * q + device_logit)


def simulate(
    n_users: int = 40_000,
    effect: float = 0.25,
    experiment_key: str = "checkout_button_v2",
    weights: tuple[float, float] = (0.5, 0.5),
    seed: int = 7,
    days: int = 14,
    retention_effect: float = 0.0,
) -> dict:
    """Generate users, assignments, and events into the DuckDB database.

    ``effect`` is the additive shift applied to the treatment arm's purchase
    logit. effect=0 produces an A/A test. ``retention_effect`` shifts the
    treatment arm's weekly return-visit logit (0 = retention unaffected, the
    honest expectation for a checkout-button change). Returns the ground truth.
    """
    rng = np.random.default_rng(seed)
    db.reset()
    con = db.connect()

    variants = ["control", "treatment"]
    salt = f"{experiment_key}::{seed}"
    start = datetime(2026, 1, 5)  # a Monday
    window = timedelta(days=days)

    # --- users ---------------------------------------------------------------
    user_ids = np.arange(1, n_users + 1, dtype=np.int64)
    q = rng.standard_normal(n_users)                       # latent quality
    device = rng.choice(DEVICES, size=n_users, p=DEVICE_P)
    country = rng.choice(COUNTRIES, size=n_users, p=COUNTRY_P)
    device_logit = np.array([DEVICE_LOGIT[d] for d in device])
    # Pre-experiment covariate: prior-period revenue, correlated with q (that
    # correlation is what CUPED uses). Noise keeps the correlation realistic.
    pre_metric = np.clip(25.0 + 12.0 * q + rng.normal(0, 4.0, n_users), 0, None)
    # Exposure time spread uniformly across the experiment window.
    offsets = rng.uniform(0, days * 86400, n_users)
    exposure_ts = start + pd.to_timedelta(offsets, unit="s")   # vectorized datetimes
    cohort_week = (exposure_ts.normalize() - pd.to_timedelta(exposure_ts.weekday, unit="D"))

    # DuckDB ingests a registered DataFrame in one shot (row-by-row executemany
    # is orders of magnitude slower and matters because validation re-runs this).
    users_df = pd.DataFrame({
        "user_id": user_ids,
        "signup_ts": exposure_ts,
        "cohort_week": cohort_week.date,
        "device": device,
        "country": country,
        "pre_metric": pre_metric,
    })
    con.execute("INSERT INTO users SELECT * FROM users_df")

    # --- assignment (real bucketing) ----------------------------------------
    variant = np.array([assign_variant(int(u), salt, variants, weights) for u in user_ids])
    is_treat = variant == "treatment"
    assign_df = pd.DataFrame({
        "experiment_key": experiment_key,
        "user_id": user_ids,
        "variant": variant,
        "assigned_ts": exposure_ts,
    })
    con.execute("INSERT INTO assignments SELECT * FROM assign_df")

    # --- funnel probabilities, per arm --------------------------------------
    p_view = _step_prob("view", q, device_logit)
    p_click = _step_prob("click", q, device_logit)
    p_cart = _step_prob("add_to_cart", q, device_logit)
    # Purchase step: treatment arm gets +effect on the logit.
    purchase_logit = BASE_LOGIT["purchase"] + Q_WEIGHT["purchase"] * q + device_logit
    p_purchase_ctrl = _sigmoid(purchase_logit)
    p_purchase_treat = _sigmoid(purchase_logit + effect)
    p_purchase = np.where(is_treat, p_purchase_treat, p_purchase_ctrl)

    # --- ground truth (closed form ATE on overall conversion) ---------------
    reach_cart = p_view * p_click * p_cart          # P(reach cart) per user
    true_ctrl_rate = float(np.mean(reach_cart * p_purchase_ctrl))
    true_treat_rate = float(np.mean(reach_cart * p_purchase_treat))
    ground_truth = {
        "experiment_key": experiment_key,
        "metric": "conversion",
        "true_control": true_ctrl_rate,
        "true_treatment": true_treat_rate,
        "true_abs_lift": true_treat_rate - true_ctrl_rate,
        "true_rel_lift": (true_treat_rate / true_ctrl_rate - 1.0) if true_ctrl_rate else 0.0,
        "effect_logit": effect,
    }

    # --- realized funnel events ---------------------------------------------
    u = rng.random((n_users, 4))
    did_view = u[:, 0] < p_view
    did_click = did_view & (u[:, 1] < p_click)
    did_cart = did_click & (u[:, 2] < p_cart)
    did_purchase = did_cart & (u[:, 3] < p_purchase)
    # Order value only for purchasers; mildly higher-quality users spend more.
    order_value = np.clip(rng.normal(42.0, 9.0, n_users) + 16.0 * q, 5.0, None)

    # Build one DataFrame per funnel step (each step a fixed offset after
    # exposure) then concatenate — fully vectorized, no per-user Python loop.
    session_id = np.char.add("s", user_ids.astype(str))
    step_spec = [
        ("exposure", np.ones(n_users, dtype=bool), 0),
        ("view", did_view, 30),
        ("click", did_click, 60),
        ("add_to_cart", did_cart, 90),
        ("purchase", did_purchase, 120),
    ]
    frames = []
    for event_type, mask, offset_s in step_spec:
        if not mask.any():
            continue
        rev = order_value if event_type == "purchase" else np.zeros(n_users)
        frames.append(pd.DataFrame({
            "experiment_key": experiment_key,
            "user_id": user_ids[mask],
            "variant": variant[mask],
            "ts": exposure_ts[mask] + pd.Timedelta(seconds=offset_s),
            "event_type": event_type,
            "revenue": rev[mask],
            "session_id": session_id[mask],
        }))
    # --- return-visit sessions (drive cohort retention over weeks) ----------
    # Weekly return probability decays over time and rises with user quality q.
    RET_BASE, RET_DECAY, MAX_WEEKS = -0.4, 0.75, 6
    ret_logit = RET_BASE + 0.4 * q + retention_effect * is_treat
    for w in range(1, MAX_WEEKS + 1):
        p_active = _sigmoid(ret_logit) * (RET_DECAY ** (w - 1))
        active = rng.random(n_users) < p_active
        if not active.any():
            continue
        jitter = pd.to_timedelta(rng.uniform(0, 6 * 86400, int(active.sum())), unit="s")
        frames.append(pd.DataFrame({
            "experiment_key": experiment_key,
            "user_id": user_ids[active],
            "variant": variant[active],
            "ts": cohort_week[active] + pd.Timedelta(days=7 * w) + jitter,
            "event_type": "session",
            "revenue": 0.0,
            "session_id": np.char.add(session_id[active], f"_w{w}"),
        }))

    events_df = pd.concat(frames, ignore_index=True)
    con.execute(
        "INSERT INTO events (experiment_key, user_id, variant, ts, event_type, revenue, session_id) "
        "SELECT * FROM events_df"
    )

    # --- experiment registry + ground-truth table ---------------------------
    con.execute(
        "INSERT OR REPLACE INTO experiments "
        "(experiment_key, name, hypothesis, unit, primary_metric, guardrail_metrics, "
        " variants, traffic, salt, status, start_ts, end_ts) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            experiment_key,
            "New checkout button",
            "A higher-contrast checkout button increases purchase conversion "
            "without hurting revenue per user.",
            "user",
            "conversion",
            json.dumps(["revenue_per_user"]),
            json.dumps(variants),
            json.dumps({"control": weights[0], "treatment": weights[1]}),
            salt,
            "running",
            start.isoformat(),
            (start + window).isoformat(),
        ],
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS ground_truth ("
        "experiment_key VARCHAR, metric VARCHAR, true_control DOUBLE, true_treatment DOUBLE, "
        "true_abs_lift DOUBLE, true_rel_lift DOUBLE, effect_logit DOUBLE)"
    )
    con.execute("DELETE FROM ground_truth WHERE experiment_key = ?", [experiment_key])
    con.execute(
        "INSERT INTO ground_truth VALUES (?, ?, ?, ?, ?, ?, ?)",
        [experiment_key, "conversion", true_ctrl_rate, true_treat_rate,
         ground_truth["true_abs_lift"], ground_truth["true_rel_lift"], effect],
    )

    n_events = con.execute("SELECT count(*) FROM events").fetchone()[0]
    n_assigned = con.execute(
        "SELECT variant, count(*) FROM assignments GROUP BY variant ORDER BY variant"
    ).fetchall()
    con.close()

    ground_truth["n_users"] = n_users
    ground_truth["n_events"] = int(n_events)
    ground_truth["assignment_counts"] = {v: c for v, c in n_assigned}
    return ground_truth


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate an experiment event stream.")
    ap.add_argument("--users", type=int, default=40_000)
    ap.add_argument("--effect", type=float, default=0.25,
                    help="additive logit shift on the treatment purchase step (0 = A/A)")
    ap.add_argument("--experiment-key", default="checkout_button_v2")
    ap.add_argument("--control-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--retention-effect", type=float, default=0.0,
                    help="additive logit shift on treatment weekly retention (0 = unaffected)")
    args = ap.parse_args()

    gt = simulate(
        n_users=args.users,
        effect=args.effect,
        experiment_key=args.experiment_key,
        weights=(args.control_weight, 1.0 - args.control_weight),
        seed=args.seed,
        days=args.days,
        retention_effect=args.retention_effect,
    )
    print(json.dumps(gt, indent=2, default=str))


if __name__ == "__main__":
    main()
