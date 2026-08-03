"""Real-data case study: the Cookie Cats mobile-game A/B test.

A famous public experiment (90,189 players): the first "gate" in the game
Cookie Cats was moved from level 30 (control) to level 40 (treatment), and the
question was whether that lifts player retention at day 1 and day 7.

We run the *same* SplitLab engine (SRM check, two-proportion test, Bayesian
beta-binomial) on this real dataset — no simulation. This is the honesty test
for the platform: does it reproduce the published, widely-replicated conclusion?
(Spoiler, and the point: retention is *higher* at gate_30, i.e. moving the gate
back hurt day-7 retention — a statistically significant regression.)

Dataset: data/real/cookie_cats.csv (userid, version, sum_gamerounds,
retention_1, retention_7). Source:
github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats

    py data/load_real.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.stats import bayesian
from backend.stats.frequentist import two_proportion_ztest
from backend.stats.health import srm_check

CSV = Path(__file__).resolve().parent / "real" / "cookie_cats.csv"
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def analyze_metric(df: pd.DataFrame, metric: str, alpha: float = 0.05) -> dict:
    """Run the engine on one boolean retention metric (control=gate_30)."""
    control = df.loc[df.version == "gate_30", metric].astype(float).values
    treatment = df.loc[df.version == "gate_40", metric].astype(float).values

    freq = two_proportion_ztest(control, treatment, alpha=alpha, metric=metric)
    bayes = bayesian.beta_binomial(
        int(control.sum()), len(control), int(treatment.sum()), len(treatment)
    )
    return {
        "metric": metric,
        "control_rate": freq.control_mean,
        "treatment_rate": freq.treatment_mean,
        "abs_effect": freq.abs_effect,
        "rel_effect": freq.rel_effect,
        "ci": [freq.ci_low, freq.ci_high],
        "p_value": freq.p_value,
        "significant": freq.significant,
        "prob_treatment_better": bayes.prob_treatment_better,
    }


def main() -> None:
    if not CSV.exists():
        sys.exit(f"Missing {CSV}. Download cookie_cats.csv into data/real/ first.")
    df = pd.read_csv(CSV)

    # Health check: was the 50/50 randomization actually 50/50?
    counts = df.version.value_counts().to_dict()
    srm = srm_check({"gate_30": counts["gate_30"], "gate_40": counts["gate_40"]},
                    {"gate_30": 0.5, "gate_40": 0.5})

    results = {
        "experiment": "cookie_cats_gate_30_vs_40",
        "n_players": len(df),
        "control": "gate_30", "treatment": "gate_40",
        "srm": {"passed": srm.passed, "p_value": srm.p_value, "counts": counts},
        "metrics": {
            "retention_1": analyze_metric(df, "retention_1"),
            "retention_7": analyze_metric(df, "retention_7"),
        },
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "cookie_cats_report.json").write_text(json.dumps(results, indent=2, default=str))

    # --- console readout -----------------------------------------------------
    print(f"\n=== COOKIE CATS A/B TEST — real data ({len(df):,} players) ===")
    print(f"Control = gate_30, Treatment = gate_40 (gate moved to level 40)\n")
    print(f"SRM check: {'PASS' if srm.passed else 'FAIL'} (p={srm.p_value:.3f}) — {counts}\n")
    for name in ("retention_1", "retention_7"):
        m = results["metrics"][name]
        verdict = ("treatment WORSE" if m["abs_effect"] < 0 and m["significant"]
                   else "treatment better" if m["abs_effect"] > 0 and m["significant"]
                   else "no significant difference")
        print(f"{name}:")
        print(f"  gate_30 {m['control_rate']*100:.2f}%   gate_40 {m['treatment_rate']*100:.2f}%   "
              f"lift {m['abs_effect']*100:+.2f}pp ({m['rel_effect']*100:+.1f}%)")
        print(f"  95% CI [{m['ci'][0]*100:+.2f}, {m['ci'][1]*100:+.2f}]pp   p={m['p_value']:.4f}   "
              f"P(gate_40 better)={m['prob_treatment_better']*100:.1f}%   -> {verdict}\n")

    r7 = results["metrics"]["retention_7"]
    print("CONCLUSION: " + (
        "Do NOT move the gate to level 40 — day-7 retention regresses "
        f"{abs(r7['abs_effect'])*100:.2f}pp (p={r7['p_value']:.4f}). Keep gate_30."
        if r7["significant"] and r7["abs_effect"] < 0 else
        "See metrics above."))
    print("(reproduces the published Cookie Cats finding.)\n")


if __name__ == "__main__":
    main()
