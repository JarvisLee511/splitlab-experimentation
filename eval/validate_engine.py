"""Monte-Carlo validation of the statistics engine.

A stats engine is only worth trusting if its error rates are what it claims. We
verify that empirically by re-running many simulated experiments where the truth
is known, and checking four things the engine must get right:

    1. A/A false-positive rate  ~= alpha       (no effect -> ~5% false wins)
    2. CI coverage of the truth  ~= 1 - alpha   (95% CIs contain the true lift 95%)
    3. A/B power                              (real effect -> detected often)
    4. Sequential peeking control              (mSPRT stays at alpha under peeking,
                                                while naive fixed-horizon peeking
                                                inflates the false-positive rate)

This uses a fast, in-memory version of the funnel DGP (no DB writes) so we can
afford thousands of replications. The model constants are imported from the
real simulator so the two stay in sync.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.stats import frequentist, sequential
from backend.stats.frequentist import two_proportion_ztest
from data.simulate import (BASE_LOGIT, DEVICE_LOGIT, DEVICE_P, DEVICES, Q_WEIGHT, _sigmoid)

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _reach_and_purchase_logit(n: int, rng: np.random.Generator):
    """Per-user P(reach cart) and the baseline purchase-step logit."""
    q = rng.standard_normal(n)
    dl = np.array([DEVICE_LOGIT[d] for d in rng.choice(DEVICES, n, p=DEVICE_P)])
    p_view = _sigmoid(BASE_LOGIT["view"] + Q_WEIGHT["view"] * q + dl)
    p_click = _sigmoid(BASE_LOGIT["click"] + Q_WEIGHT["click"] * q + dl)
    p_cart = _sigmoid(BASE_LOGIT["add_to_cart"] + Q_WEIGHT["add_to_cart"] * q + dl)
    reach = p_view * p_click * p_cart
    purchase_logit = BASE_LOGIT["purchase"] + Q_WEIGHT["purchase"] * q + dl
    return reach, purchase_logit


def true_lift(effect: float, n: int = 4_000_000, seed: int = 123) -> float:
    """High-precision population average treatment effect on conversion."""
    rng = np.random.default_rng(seed)
    reach, pl = _reach_and_purchase_logit(n, rng)
    return float(np.mean(reach * _sigmoid(pl + effect)) - np.mean(reach * _sigmoid(pl)))


def _draw_experiment(n: int, effect: float, rng: np.random.Generator):
    """One simulated experiment: returns converted flags split by arm (random 50/50)."""
    reach, pl = _reach_and_purchase_logit(n, rng)
    is_treat = rng.random(n) < 0.5
    p_conv = reach * _sigmoid(pl + np.where(is_treat, effect, 0.0))
    converted = rng.random(n) < p_conv
    return converted[~is_treat], converted[is_treat]


def fixed_horizon_trials(reps: int, n: int, effect: float, alpha: float, seed: int) -> dict:
    """Frequentist A/A or A/B replications: false-positive/power + CI coverage."""
    rng = np.random.default_rng(seed)
    truth = true_lift(effect)
    n_sig = 0
    n_cover = 0
    for _ in range(reps):
        c, t = _draw_experiment(n, effect, rng)
        res = two_proportion_ztest(c, t, alpha)
        n_sig += res.significant
        n_cover += (res.ci_low <= truth <= res.ci_high)
    return {
        "reps": reps, "n": n, "effect": effect, "true_lift": truth,
        "reject_rate": n_sig / reps,          # false-positive rate if effect==0, else power
        "ci_coverage": n_cover / reps,
        "alpha": alpha,
    }


def sequential_peeking_trials(reps: int, n: int, alpha: float, n_looks: int, tau2: float, seed: int) -> dict:
    """Under A/A, compare naive fixed-horizon peeking vs mSPRT across many looks."""
    rng = np.random.default_rng(seed)
    look_idx = np.linspace(n // n_looks, n, n_looks, dtype=int) - 1
    naive_fp = 0
    msprt_fp = 0
    for _ in range(reps):
        reach, pl = _reach_and_purchase_logit(n, rng)
        is_treat = rng.random(n) < 0.5
        converted = rng.random(n) < (reach * _sigmoid(pl))  # effect = 0 (A/A)
        c_mask, t_mask = ~is_treat, is_treat
        cum_c = np.cumsum(c_mask)
        cum_t = np.cumsum(t_mask)
        cum_sc = np.cumsum(converted & c_mask)
        cum_st = np.cumsum(converted & t_mask)
        n_c, n_t = cum_c[look_idx], cum_t[look_idx]
        s_c, s_t = cum_sc[look_idx], cum_st[look_idx]

        # naive: reject if ANY look's fixed-horizon p < alpha (the peeking sin)
        naive_reject = False
        for k in range(n_looks):
            if n_c[k] and n_t[k]:
                pc, pt = s_c[k] / n_c[k], s_t[k] / n_t[k]
                var = pc * (1 - pc) / n_c[k] + pt * (1 - pt) / n_t[k]
                if var > 0:
                    z = (pt - pc) / np.sqrt(var)
                    if 2 * stats.norm.sf(abs(z)) < alpha:
                        naive_reject = True
                        break
        naive_fp += naive_reject

        # mSPRT: always-valid, running-min p-value
        seq = sequential.sequential_scan(n_c, s_c, n_t, s_t, tau2=tau2, alpha=alpha)
        msprt_fp += seq[-1].reject
    return {
        "reps": reps, "n": n, "n_looks": n_looks, "alpha": alpha, "tau2": tau2,
        "naive_peeking_fp_rate": naive_fp / reps,
        "msprt_fp_rate": msprt_fp / reps,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--n", type=int, default=40000)  # the published reports/validation.json run
    ap.add_argument("--effect", type=float, default=0.25)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--looks", type=int, default=10)
    args = ap.parse_args()

    tau2 = (0.01) ** 2  # mixing-prior scale: expect effects on the order of ~1pp
    t0 = time.time()

    aa = fixed_horizon_trials(args.reps, args.n, 0.0, args.alpha, seed=1)
    ab = fixed_horizon_trials(args.reps, args.n, args.effect, args.alpha, seed=2)
    seq = sequential_peeking_trials(args.reps, args.n, args.alpha, args.looks, tau2, seed=3)

    report = {"aa": aa, "ab": ab, "sequential": seq, "runtime_s": round(time.time() - t0, 1)}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "validation.json").write_text(json.dumps(report, indent=2))

    print(f"\n=== ENGINE VALIDATION ({args.reps} reps, n={args.n}/experiment) ===\n")
    print(f"A/A (no true effect):")
    print(f"  false-positive rate = {aa['reject_rate']*100:5.2f}%   (target {args.alpha*100:.0f}%)")
    print(f"  95% CI coverage      = {aa['ci_coverage']*100:5.2f}%   (target 95%)")
    print(f"\nA/B (true lift = {ab['true_lift']*100:.3f}pp):")
    print(f"  power (reject rate)  = {ab['reject_rate']*100:5.2f}%")
    print(f"  95% CI coverage      = {ab['ci_coverage']*100:5.2f}%   (target 95%)")
    print(f"\nSequential peeking ({args.looks} looks under A/A):")
    print(f"  naive fixed-horizon  = {seq['naive_peeking_fp_rate']*100:5.2f}%   <- inflated by peeking")
    print(f"  mSPRT always-valid   = {seq['msprt_fp_rate']*100:5.2f}%   <- controlled at alpha")
    print(f"\n(runtime {report['runtime_s']}s; saved reports/validation.json)")


if __name__ == "__main__":
    main()
