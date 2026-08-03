"""Ship / no-ship decision report.

Turns the raw statistics into the recommendation a stakeholder actually needs,
following the order a disciplined experiment readout should:

    1. Trust      -- did the SRM health check pass? If not, stop; nothing else
                     is trustworthy.
    2. Primary    -- is the primary metric a statistically significant win, and
                     is the effect practically meaningful?
    3. Guardrails -- did any guardrail metric regress?
    4. Corroborate-- does the Bayesian view agree (high P(better), low risk)?

The output is a machine-readable verdict plus plain-language rationale bullets.
"""

from __future__ import annotations

from . import analyze, db

# A win below this relative lift may be statistically real but not worth shipping.
PRACTICAL_REL_LIFT = 0.01  # 1%


def decision_report(experiment_key: str, con=None) -> dict:
    own = con is None
    if own:
        con = db.connect(read_only=True)
    try:
        res = analyze.analyze(experiment_key, con=con)
    finally:
        if own:
            con.close()

    srm = res["health"]["srm"]
    conv = res["frequentist"]["conversion"]
    rev = res["frequentist"]["revenue_per_user"]
    bayes = res["bayesian"]

    rationale: list[str] = []

    # 1. Trust
    if not srm["passed"]:
        return {
            "experiment_key": experiment_key,
            "verdict": "DO_NOT_TRUST",
            "headline": "Sample ratio mismatch — results are not trustworthy.",
            "rationale": [srm["message"]],
            "analysis": res,
        }
    rationale.append(f"Health: SRM check passed (p={srm['p_value']:.3f}); randomization looks sound.")

    # 2. Primary metric
    primary_win = conv["significant"] and conv["abs_effect"] > 0
    practical = abs(conv["rel_effect"]) >= PRACTICAL_REL_LIFT
    rationale.append(
        f"Primary (conversion): {conv['rel_effect']*100:+.1f}% relative "
        f"({conv['abs_effect']*100:+.2f}pp), 95% CI [{conv['ci_low']*100:+.2f}, "
        f"{conv['ci_high']*100:+.2f}]pp, p={conv['p_value']:.2g}."
    )

    # 3. Guardrail: revenue per user must not regress significantly
    guardrail_regressed = rev["significant"] and rev["abs_effect"] < 0
    if guardrail_regressed:
        rationale.append(
            f"Guardrail (revenue/user) REGRESSED: {rev['rel_effect']*100:+.1f}% (p={rev['p_value']:.2g})."
        )
    else:
        rationale.append(
            f"Guardrail (revenue/user): {rev['rel_effect']*100:+.1f}% (p={rev['p_value']:.2g}); no significant regression."
        )

    # 4. Bayesian corroboration
    rationale.append(
        f"Bayesian: P(treatment better) = {bayes['prob_treatment_better']*100:.1f}%, "
        f"expected loss if shipped = {bayes['expected_loss_ship']*100:.3f}pp."
    )

    # --- verdict ------------------------------------------------------------
    if primary_win and practical and not guardrail_regressed and bayes["prob_treatment_better"] >= 0.95:
        verdict = "SHIP"
        headline = (f"Ship it. Conversion up {conv['rel_effect']*100:+.1f}% "
                    f"with no guardrail regression.")
    elif primary_win and guardrail_regressed:
        verdict = "DO_NOT_SHIP"
        headline = "Do not ship: conversion improved but a guardrail metric regressed."
    elif conv["significant"] and conv["abs_effect"] < 0:
        verdict = "DO_NOT_SHIP"
        headline = f"Do not ship: conversion dropped {conv['rel_effect']*100:+.1f}%."
    elif primary_win and not practical:
        verdict = "INCONCLUSIVE"
        headline = "Statistically significant but below the practical-significance threshold."
    else:
        verdict = "INCONCLUSIVE"
        headline = "No significant effect detected; consider running longer or increasing power."

    return {
        "experiment_key": experiment_key,
        "verdict": verdict,
        "headline": headline,
        "rationale": rationale,
        "analysis": res,
    }


if __name__ == "__main__":
    import json
    import sys
    key = sys.argv[1] if len(sys.argv) > 1 else "checkout_button_v2"
    r = decision_report(key)
    print(f"VERDICT: {r['verdict']}\n{r['headline']}\n")
    for b in r["rationale"]:
        print(" -", b)
