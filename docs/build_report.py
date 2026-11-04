# -*- coding: utf-8 -*-
"""Build docs/index.html — the static validation report served on GitHub Pages.

Every figure on the page is read out of reports/*.json rather than typed in, so
the page cannot drift away from what the engine actually produced. Regenerate
after any rerun:

    py eval/validate_engine.py --reps 1000 --n 40000
    py data/load_real.py
    py docs/build_report.py
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT = ROOT / "docs" / "index.html"

V = json.loads((REPORTS / "validation.json").read_text(encoding="utf-8"))
CC = json.loads((REPORTS / "cookie_cats_report.json").read_text(encoding="utf-8"))
DEMO = json.loads((REPORTS / "demo_experiment.json").read_text(encoding="utf-8"))

REPO = "https://github.com/JarvisLee511/splitlab-experimentation"
PORTFOLIO = "https://jarvislee511.github.io/Personal-Website/"


# ── formatting helpers ───────────────────────────────────────────────────────
def pct(x: float, dp: int = 1) -> str:
    return f"{x * 100:.{dp}f}%"


def pp(x: float, dp: int = 2, sign: bool = True) -> str:
    s = f"{x * 100:+.{dp}f}" if sign else f"{x * 100:.{dp}f}"
    return f"{s}pp"


def num(n: int) -> str:
    return f"{n:,}"


# ── chart 1: false-positive rate under repeated peeking ──────────────────────
def peeking_chart() -> str:
    """One axis, three marks, direct labels. No legend, no frame, no gridlines."""
    # viewBox runs wider than the plotted axis so the direct labels have room to
    # sit outside it without being clipped.
    w, h, x0, x1 = 810, 132, 24, 552
    xmax = 0.22

    def sx(v: float) -> float:
        return x0 + (v / xmax) * (x1 - x0)

    marks = [
        (V["sequential"]["naive_peeking_fp_rate"], "naive fixed-horizon test", "red", 34),
        (V["aa"]["alpha"], "nominal α", "rule", 68),
        (V["sequential"]["msprt_fp_rate"], "mSPRT, always-valid", "slate", 102),
    ]
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="False-positive rate '
           f'under ten looks: naive {pct(marks[0][0])}, nominal {pct(marks[1][0], 0)}, '
           f'mSPRT {pct(marks[2][0])}." class="fig">']

    # the reference line for nominal alpha runs the full height — it is the target
    out.append(f'<line x1="{sx(0.05):.1f}" y1="18" x2="{sx(0.05):.1f}" y2="{h - 16}" '
               f'class="ref-v"/>')
    # baseline axis
    out.append(f'<line x1="{x0}" y1="{h - 16}" x2="{x1}" y2="{h - 16}" class="axis"/>')
    for v in (0.0, 0.05, 0.10, 0.15, 0.20):
        out.append(f'<text x="{sx(v):.1f}" y="{h - 4}" class="tick" '
                   f'text-anchor="middle">{v * 100:.0f}%</text>')

    for value, label, kind, y in marks:
        cls = {"red": "dot-red", "slate": "dot-slate", "rule": "dot-ref"}[kind]
        tcls = {"red": "lab-red", "slate": "lab-slate", "rule": "lab-ref"}[kind]
        out.append(f'<line x1="{x0}" y1="{y}" x2="{sx(value):.1f}" y2="{y}" class="stem {cls}"/>')
        out.append(f'<circle cx="{sx(value):.1f}" cy="{y}" r="4.5" class="{cls}"/>')
        out.append(f'<text x="{sx(value) + 12:.1f}" y="{y + 4}" class="lab {tcls}">'
                   f'{pct(value)} &#160;<tspan class="lab-what">{label}</tspan></text>')
    out.append("</svg>")
    return "\n".join(out)


# ── chart 2: the always-valid confidence sequence ────────────────────────────
def sequence_chart() -> str:
    """One vertical interval per look — the classic range plot.

    An earlier draft drew this as a shaded band with a line through it. Look 1's
    interval is ten times the width of look 20's, so the band swallowed the whole
    y-range and flattened everything after look 3 into a smear. Drawn as discrete
    vertical intervals the narrowing *is* the chart, and whether each one clears
    zero is readable at a glance.
    """
    looks = DEMO["sequential_over_time"]["looks"]
    first = DEMO["sequential_over_time"]["first_reject_look"]
    w, h = 810, 250
    l, r, t, b = 44, 118, 20, 34
    lo = min(k["ci_low"] for k in looks)
    hi = max(k["ci_high"] for k in looks)
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    n = len(looks)

    def sx(i: int) -> float:
        return l + (i / (n - 1)) * (w - l - r)

    def sy(v: float) -> float:
        return t + (hi - v) / (hi - lo) * (h - t - b)

    last = looks[-1]
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Always-valid confidence '
           f'interval at each of {n} looks. The intervals narrow as data accumulates '
           f'and stop containing zero from look {first} onward." class="fig">']

    # zero is the decision boundary — the only reference line that earns its ink
    out.append(f'<line x1="{l - 8}" y1="{sy(0):.1f}" x2="{w - r + 8}" y2="{sy(0):.1f}" '
               f'class="ref-h"/>')
    for v in (-0.04, -0.02, 0.0, 0.02, 0.04):
        if lo <= v <= hi:
            lab = "0" if v == 0 else f"{v * 100:+.0f}"
            out.append(f'<text x="{l - 14}" y="{sy(v) + 3.5:.1f}" class="tick" '
                       f'text-anchor="end">{lab}</text>')
    out.append(f'<text x="{l - 14}" y="{t - 6}" class="tick" text-anchor="end">pp</text>')

    # the look at which the interval first clears zero
    fx = sx(first - 1)
    out.append(f'<line x1="{fx:.1f}" y1="{t + 4}" x2="{fx:.1f}" y2="{h - b}" class="ref-v"/>')
    out.append(f'<text x="{fx + 6:.1f}" y="{t + 4}" class="tick lab-red">'
               f'clears zero from look {first} &#183; {num(looks[first - 1]["n"])} users</text>')

    for i, k in enumerate(looks):
        x = sx(i)
        cls = "iv-sig" if k["reject"] else "iv-ns"
        out.append(f'<line x1="{x:.1f}" y1="{sy(k["ci_low"]):.1f}" x2="{x:.1f}" '
                   f'y2="{sy(k["ci_high"]):.1f}" class="iv {cls}"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{sy(k["delta"]):.1f}" r="2.4" '
                   f'class="{"dot-slate" if k["reject"] else "dot-ns"}"/>')

    out.append(f'<text x="{sx(n - 1) + 10:.1f}" y="{sy(last["delta"]) + 4:.1f}" '
               f'class="lab lab-slate">{pp(last["delta"])}'
               f'<tspan class="lab-what"> measured lift</tspan></text>')
    out.append(f'<text x="{l}" y="{h - 8}" class="tick" text-anchor="middle">'
               f'{num(looks[0]["n"])}</text>')
    out.append(f'<text x="{sx(n - 1):.1f}" y="{h - 8}" class="tick" text-anchor="middle">'
               f'{num(last["n"])} users</text>')
    out.append("</svg>")
    return "\n".join(out)


# ── the five validation rows ─────────────────────────────────────────────────
CHECKS = [
    ("A/A false-positive rate", pct(V["aa"]["reject_rate"], 1), pct(V["aa"]["alpha"], 0),
     "With no true effect the engine should cry wolf 5% of the time. It does."),
    ("95% CI coverage, A/A", pct(V["aa"]["ci_coverage"], 1), "95%",
     "The interval contains the truth as often as it advertises."),
    ("Statistical power", pct(V["ab"]["reject_rate"], 1), "~80%",
     f"Against a real {pp(V['ab']['true_lift'], 2)} lift at n = {num(V['ab']['n'])} "
     f"per arm — matching the power calculation."),
    ("95% CI coverage, A/B", pct(V["ab"]["ci_coverage"], 1), "95%",
     "Coverage holds when there is something to find, not just when there isn't."),
    ("Peeking, mSPRT", pct(V["sequential"]["msprt_fp_rate"], 1), "≤ 5%",
     f"{V['sequential']['n_looks']} looks at the same A/A experiment. Conservative, "
     f"which is the correct direction to err."),
    ("Peeking, naive", pct(V["sequential"]["naive_peeking_fp_rate"], 1),
     "<span class=\"is-bug\">the bug</span>",
     "The same 10 looks with an ordinary fixed-horizon z-test. This row is why "
     "sequential testing exists."),
]


def checks_table() -> str:
    rows = []
    for name, measured, target, note in CHECKS:
        bug = "naive" in name
        rows.append(
            f'<tr{" class=\"row-bug\"" if bug else ""}>'
            f'<th scope="row">{name}</th>'
            f'<td class="n {"v-red" if bug else "v-slate"}" data-label="measured">{measured}</td>'
            f'<td class="n t" data-label="target">{target}</td>'
            f'<td class="why">{note}</td></tr>'
        )
    return "\n".join(rows)


def cookie_rows() -> str:
    order = ["retention_1", "retention_7"]
    label = {"retention_1": "Day-1 retention", "retention_7": "Day-7 retention"}
    rows = []
    for k in order:
        m = CC["metrics"][k]
        sig = m["significant"]
        rows.append(
            f'<tr>'
            f'<th scope="row">{label[k]}</th>'
            f'<td class="n" data-label="gate 30">{pct(m["control_rate"], 2)}</td>'
            f'<td class="n" data-label="gate 40">{pct(m["treatment_rate"], 2)}</td>'
            f'<td class="n {"v-red" if sig else ""}" data-label="lift">{pp(m["abs_effect"])}</td>'
            f'<td class="n" data-label="95% CI">[{pp(m["ci"][0])}, {pp(m["ci"][1])}]</td>'
            f'<td class="n" data-label="p">{m["p_value"]:.4f}</td>'
            f'<td class="verdict">{"treatment worse" if sig else "no difference"}</td>'
            f'</tr>'
        )
    return "\n".join(rows)


LAYERS = [
    ("Assignment", "backend/assignment.py",
     "Deterministic hash bucketing, sticky assignment, feature-flag serving, traffic "
     "allocation. The offline simulator and the live API share the same bucketing code, "
     "so a bug cannot hide in one and not the other."),
    ("Statistics", "backend/stats/",
     "Two-proportion z-test and Welch t-test with intervals, power and MDE; Bayesian "
     "beta-binomial (P(better), expected loss, credible interval); sequential mSPRT; "
     "CUPED variance reduction; Bonferroni / Holm / Benjamini-Hochberg; SRM. Written "
     "from first principles, not called from a library."),
    ("Analysis", "backend/analysis/",
     "Conversion funnel, weekly cohort retention, and segment breakdowns with a "
     "Simpson's-paradox guard — the places where an average hides the effect."),
    ("Decision", "backend/report.py",
     "Folds trust → primary → guardrail → Bayesian into one verdict: "
     "SHIP, DO&nbsp;NOT&nbsp;SHIP, INCONCLUSIVE, or DO&nbsp;NOT&nbsp;TRUST, with the "
     "reasoning printed underneath it."),
]

REFS = [
    ("CUPED", "Deng, Xu, Kohavi &amp; Walker (2013), <em>Improving the Sensitivity of "
              "Online Controlled Experiments by Utilizing Pre-Experiment Data</em>"),
    ("Sequential", "Johari, Koomen, Pekelis &amp; Walsh (2017), <em>Peeking at "
                   "A/B Tests</em> — the mSPRT"),
    ("SRM", "Fabijan et al., <em>Diagnosing Sample Ratio Mismatch in Online "
            "Controlled Experiments</em>"),
    ("Data", '<a href="https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats">'
             "Cookie Cats</a>, the public mobile-games retention experiment"),
]

srm = CC["srm"]
conv = DEMO["analysis"]["frequentist"]["conversion"]
bayes = DEMO["analysis"]["bayesian"]
cuped = DEMO["analysis"]["cuped"]
seq_first = DEMO["sequential_over_time"]["first_reject_look"]
seq_n = DEMO["sequential_over_time"]["looks"][seq_first - 1]["n"]

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SplitLab &middot; proving an experimentation engine is correct</title>
<meta name="description" content="A self-built A/B testing platform whose statistics
engine is validated against known ground truth: {pct(V['aa']['reject_rate'])} A/A
false-positive rate, {pct(V['aa']['ci_coverage'])} interval coverage, and peeking
controlled from {pct(V['sequential']['naive_peeking_fp_rate'])} down to
{pct(V['sequential']['msprt_fp_rate'])}.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%23FBFAF6'/%3E%3Crect x='6' y='9' width='9' height='15' fill='%231B1B1A'/%3E%3Crect x='17' y='13' width='9' height='11' fill='%23A6300E'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
/* One number leads the page and the evidence follows, Tufte-style: data ink first,
   no motion anywhere, because the page is meant to be read still. */
:root{{
  --ground:#FBFAF6;      /* warm paper */
  --ink:#1B1B1A;
  --mute:#5C5550;
  --rule:#D8D2C2;
  --red:#A6300E;         /* encodes: uncontrolled, regression, the failure mode */
  --slate:#3E4A5C;       /* encodes: the engine, controlled */
  --serif:"EB Garamond","Microsoft JhengHei","微軟正黑體","PingFang TC",Georgia,serif;
  --sans:"IBM Plex Sans","Microsoft JhengHei","微軟正黑體","PingFang TC",system-ui,sans-serif;
  --mono:"IBM Plex Mono","Microsoft JhengHei","微軟正黑體",ui-monospace,monospace;
  --measure:40rem;
  --margin-col:13rem;
}}
*,*::before,*::after{{box-sizing:border-box}}
html,body{{overflow-x:clip}}
html{{-webkit-text-size-adjust:100%}}
body{{
  margin:0;background:var(--ground);color:var(--ink);
  font:400 1.0625rem/1.58 var(--serif);
  font-variant-numeric:tabular-nums;
  padding:0 1.5rem 5rem;
  text-rendering:optimizeLegibility;
}}
.wrap{{max-width:calc(var(--measure) + var(--margin-col) + 3rem);margin:0 auto}}

/* ── masthead ─────────────────────────────────────────────────────────── */
.mast{{
  display:flex;flex-wrap:wrap;gap:.5rem 1.25rem;align-items:baseline;
  padding:1.5rem 0 .7rem;border-bottom:1px solid var(--ink);
  font:600 .625rem/1.4 var(--sans);letter-spacing:.13em;text-transform:uppercase;
}}
.mast b{{font-weight:600}}
.mast span{{color:var(--mute);font-weight:400}}
.mast a{{margin-left:auto;color:var(--ink);text-decoration:none;border-bottom:1px solid var(--rule)}}
.mast a:hover{{border-bottom-color:var(--ink)}}

/* ── stat hero ────────────────────────────────────────────────────────── */
.hero{{padding:3.5rem 0 2.75rem;border-bottom:1px solid var(--rule)}}
.figure{{
  font:500 clamp(4.75rem,15vw,9.5rem)/.86 var(--serif);
  color:var(--red);letter-spacing:-.035em;
  margin:0 0 .5rem;overflow-wrap:anywhere;min-width:0;
}}
.hero h1{{
  font:400 clamp(1.5rem,4.1vw,2.3rem)/1.24 var(--serif);
  margin:0;max-width:34ch;letter-spacing:-.005em;text-wrap:pretty;
}}
.hero h1 .quiet{{color:var(--slate)}}
.hero .qual{{
  margin:1.5rem 0 0;max-width:52ch;color:var(--mute);
  font-size:.9375rem;line-height:1.55;
}}
.hero .qual code{{font:400 .875rem var(--mono);color:var(--ink)}}

/* ── section rhythm: rules, never boxes ───────────────────────────────── */
section{{padding:2.75rem 0 0}}
section + section{{border-top:1px solid var(--rule);margin-top:2.75rem}}
h2{{
  font:600 .625rem/1.4 var(--sans);letter-spacing:.14em;text-transform:uppercase;
  color:var(--mute);margin:0 0 1.15rem;
}}
h2 .no{{color:var(--red);margin-right:.6rem}}
h3{{font:500 1.1875rem/1.35 var(--serif);margin:2rem 0 .5rem;letter-spacing:-.005em}}
p{{margin:0 0 1rem;max-width:var(--measure);text-wrap:pretty}}
.lede{{font-size:1.125rem}}
em{{font-style:italic}}
a{{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--rule)}}
a:hover{{border-bottom-color:var(--red);color:var(--red)}}

/* marginalia — Tufte's side-notes, in the margin on wide screens */
.holder{{display:grid;grid-template-columns:minmax(0,var(--measure)) var(--margin-col);
  gap:0 2.5rem;align-items:start}}
.note{{
  font:400 .8125rem/1.5 var(--sans);color:var(--mute);
  border-top:1px solid var(--rule);padding-top:.5rem;margin:.35rem 0 1rem;
}}
.note b{{color:var(--ink);font-weight:600}}

/* ── tables: hairlines only, tabular figures ──────────────────────────── */
.tw{{overflow-x:auto;margin:0 0 1rem}}
table{{border-collapse:collapse;width:100%;font-size:.9375rem}}
caption{{
  caption-side:bottom;text-align:left;padding-top:.7rem;
  font:400 .8125rem/1.5 var(--sans);color:var(--mute);
}}
caption code{{font:400 .75rem var(--mono)}}
thead th{{
  font:600 .5625rem/1.3 var(--sans);letter-spacing:.11em;text-transform:uppercase;
  color:var(--mute);text-align:left;padding:0 .85rem .45rem 0;
  border-bottom:1px solid var(--ink);white-space:nowrap;
}}
thead th.n,tbody td.n{{text-align:right}}
tbody th{{font:400 .9375rem/1.45 var(--serif);text-align:left;padding:.5rem .85rem .5rem 0}}
tbody td{{padding:.5rem .85rem .5rem 0;border-bottom:1px solid var(--rule);vertical-align:baseline}}
tbody th{{border-bottom:1px solid var(--rule);vertical-align:baseline}}
tbody tr:last-child th,tbody tr:last-child td{{border-bottom:0}}
td.n,th.n{{font:500 .9375rem/1.45 var(--mono);white-space:nowrap}}
td.t{{color:var(--mute)}}
.v-red{{color:var(--red)}}
.v-slate{{color:var(--slate)}}
.is-bug{{color:var(--red);font:400 .8125rem var(--sans);letter-spacing:.02em}}
.row-bug th{{color:var(--red)}}
td.why{{font-size:.875rem;color:var(--mute);min-width:17rem;line-height:1.48}}
td.verdict{{font:400 .8125rem var(--sans);color:var(--mute);white-space:nowrap}}

/* ── figures ──────────────────────────────────────────────────────────── */
figure{{margin:1.5rem 0 1rem;max-width:var(--measure)}}
figure.wide{{max-width:none}}
.fig{{width:100%;height:auto;display:block;overflow:visible}}
figcaption{{
  font:400 .8125rem/1.5 var(--sans);color:var(--mute);
  border-top:1px solid var(--rule);padding-top:.5rem;margin-top:.75rem;
}}
.shot{{width:100%;height:auto;display:block;border:1px solid var(--rule)}}
svg .axis{{stroke:var(--ink);stroke-width:1}}
svg .ref-v,svg .ref-h{{stroke:var(--rule);stroke-width:1;stroke-dasharray:3 3}}
svg .stem{{stroke-width:1;opacity:.42}}
svg .stem.dot-red{{stroke:var(--red)}}
svg .stem.dot-slate{{stroke:var(--slate)}}
svg .stem.dot-ref{{stroke:var(--mute)}}
svg circle.dot-red{{fill:var(--red)}}
svg circle.dot-slate{{fill:var(--slate)}}
svg circle.dot-ref{{fill:var(--ground);stroke:var(--mute);stroke-width:1.5}}
svg .iv{{stroke-width:2;stroke-linecap:round}}
svg .iv-sig{{stroke:var(--slate);opacity:.85}}   /* interval clears zero */
svg .iv-ns{{stroke:var(--slate);opacity:.28}}    /* interval still contains zero */
svg circle.dot-ns{{fill:var(--slate);opacity:.45}}
svg .tick{{font:400 .625rem var(--sans);fill:var(--mute)}}
svg .lab{{font:500 .8125rem var(--mono)}}
svg .lab-red{{fill:var(--red)}}
svg .lab-slate{{fill:var(--slate)}}
svg .lab-ref{{fill:var(--mute)}}
svg .lab-what{{font:400 .6875rem var(--sans)}}

/* ── verdict block: the one place with a coloured spine ───────────────── */
.verdict-block{{border-left:2px solid var(--slate);padding:.15rem 0 .15rem 1.15rem;
  margin:1.5rem 0;max-width:var(--measure)}}
.verdict-block .tag{{
  font:600 .625rem/1 var(--sans);letter-spacing:.14em;text-transform:uppercase;
  color:var(--slate);display:block;margin-bottom:.5rem;
}}
.verdict-block p{{margin:0 0 .5rem;font-size:1.0625rem}}
.verdict-block ul{{margin:.65rem 0 0;padding-left:1.05rem;font-size:.875rem;
  color:var(--mute);line-height:1.55;font-family:var(--sans)}}
.verdict-block li{{margin-bottom:.3rem}}
.verdict-block li::marker{{color:var(--rule)}}

/* ── definition-style layer list ──────────────────────────────────────── */
dl{{margin:1.25rem 0 0;max-width:var(--measure)}}
dt{{
  font:500 1rem/1.4 var(--serif);border-top:1px solid var(--rule);
  padding-top:.75rem;margin-top:1rem;
}}
dt code{{font:400 .75rem var(--mono);color:var(--mute);margin-left:.5rem;
  letter-spacing:-.01em}}
dd{{margin:.3rem 0 0;font-size:.9375rem;color:var(--mute);line-height:1.55}}

/* ── run-it block ─────────────────────────────────────────────────────── */
pre{{
  font:400 .8125rem/1.7 var(--mono);background:none;color:var(--ink);
  border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);
  padding:.9rem 0;margin:1.25rem 0;overflow-x:auto;max-width:var(--measure);
}}
pre .c{{color:var(--mute)}}

footer{{
  border-top:1px solid var(--ink);margin-top:3.25rem;padding-top:1.15rem;
  font:400 .8125rem/1.6 var(--sans);color:var(--mute);
  display:flex;flex-wrap:wrap;gap:.4rem 1.5rem;
}}
footer a{{border-bottom-color:var(--rule)}}
footer .sp{{margin-left:auto}}

@media (max-width:63rem){{
  .holder{{grid-template-columns:minmax(0,1fr)}}
  .note{{max-width:var(--measure)}}
}}
@media (max-width:34rem){{
  body{{padding:0 1.15rem 3.5rem;font-size:1.09375rem}}
  .hero{{padding:2.5rem 0 2rem}}
  .mast a{{margin-left:0}}
  footer .sp{{margin-left:0}}

  /* Stack the tables. A four-column table with a prose column, or a seven-column
     one, cannot be read at 375px — side-scrolling a data table is a worse answer
     than restating each row as a small block with its labels inline. */
  .tw{{overflow-x:visible}}
  table,tbody,tr,tbody th,tbody td{{display:block}}
  thead{{display:none}}
  caption{{display:block;padding-top:.9rem}}
  tbody tr{{padding:.95rem 0;border-bottom:1px solid var(--rule)}}
  tbody tr:last-child{{border-bottom:0}}
  tbody th{{border:0;padding:0 0 .4rem;font-size:1.0625rem;font-weight:500}}
  tbody td{{border:0;padding:0;text-align:left}}
  tbody td.n{{
    display:inline-block;margin:0 1.4rem .2rem 0;text-align:left;
  }}
  tbody td.n::before{{
    content:attr(data-label);display:block;
    font:600 .5625rem/1.5 var(--sans);letter-spacing:.11em;text-transform:uppercase;
    color:var(--mute);
  }}
  td.why{{min-width:0;padding-top:.5rem;font-size:.9375rem}}
  td.verdict{{padding-top:.35rem}}
  .row-bug .is-bug{{display:inline-block}}
}}
@media print{{
  body{{padding:0}}
  a{{border:0}}
}}
</style>
</head>
<body>
<div class="wrap">

<header class="mast">
  <b>SplitLab</b>
  <span>Self-built experimentation platform</span>
  <span>Che-Wei&nbsp;(Jarvis)&nbsp;Lee</span>
  <a href="{REPO}">Source &#8594;</a>
</header>

<div class="hero">
  <p class="figure">{pct(V['sequential']['naive_peeking_fp_rate'])}</p>
  <h1>of A/A tests declare a false winner if you check the results ten times.
      <span class="quiet">This engine reports {pct(V['sequential']['msprt_fp_rate'])}.</span></h1>
  <p class="qual">SplitLab is an A/B testing platform &mdash; assignment, statistics,
    analytics, and an automated ship decision. What makes it worth reading is that it
    does not ask you to trust its p-values. It measures them against known ground truth
    over {num(V['sequential']['reps'])} simulated experiments, and every number on this
    page is read straight out of <code>reports/validation.json</code>. The seeds are
    fixed: run <code>eval/validate_engine.py</code> and you get these figures back.</p>
</div>

<section>
  <h2><span class="no">01</span> Does the engine's error control actually hold?</h2>
  <div class="holder">
    <div>
      <p class="lede">An experimentation platform's entire output is a claim about
        uncertainty. If the error rates are wrong, every number it prints is wrong &mdash;
        and nothing on the dashboard would tell you. So the engine is pointed at
        experiments whose true answer is known in advance.</p>
      <div class="tw">
        <table>
          <thead><tr>
            <th>Check</th><th class="n">Measured</th><th class="n">Target</th><th>What it means</th>
          </tr></thead>
          <tbody>
{checks_table()}
          </tbody>
          <caption>{num(V['aa']['reps'])} simulated experiments per row,
            n&nbsp;=&nbsp;{num(V['aa']['n'])} per arm, &alpha;&nbsp;=&nbsp;{V['aa']['alpha']}.
            Source: <code>reports/validation.json</code>.</caption>
        </table>
      </div>
    </div>
    <p class="note"><b>Why the last two rows are the interesting ones.</b> Almost any
      A/B project can compute a p-value. The question a practitioner asks is what
      happens when someone watches the dashboard every day and stops the moment it
      turns green. The answer, measured here, is that a fixed-horizon test fires
      falsely about one time in five.</p>
  </div>

  <figure class="wide">
    {peeking_chart()}
    <figcaption>False-positive rate under {V['sequential']['n_looks']} looks at an
      experiment with no true effect. The dashed line is the {pct(V['aa']['alpha'], 0)}
      rate the test promises.</figcaption>
  </figure>
</section>

<section>
  <h2><span class="no">02</span> Where the ground truth comes from</h2>
  <div class="holder">
    <div>
      <p>You cannot validate an engine on real data, because real data has no known
        answer &mdash; if the engine and the world disagree, you learn nothing about
        which one is wrong. So the simulator injects an effect of a chosen size into
        the event stream, which fixes the true lift at
        {pp(V['ab']['true_lift'], 2, sign=False)}. The engine is then asked to find it
        without being told it is there.</p>
      <p>On the demo experiment it recovers
        <strong>{pp(conv['abs_effect'])}</strong> with a 95% interval of
        [{pp(conv['ci_low'])}, {pp(conv['ci_high'])}] &mdash; which contains the
        truth &mdash; at p&nbsp;=&nbsp;{conv['p_value']:.4f}. The Bayesian side agrees
        independently: P(treatment better)&nbsp;=&nbsp;{pct(bayes['prob_treatment_better'], 1)},
        expected loss from shipping {pp(bayes['expected_loss_ship'], 4)}. CUPED cuts
        variance by {pct(cuped['variance_reduction'], 1)} using a pre-period covariate
        correlated r&nbsp;=&nbsp;{cuped['correlation']:.2f}.</p>
    </div>
    <p class="note"><b>The trick, stated plainly.</b> Manufacture the answer, hide it,
      then check whether the machine finds it &mdash; and repeat until the hit rate
      itself is a statistic. That is the difference between a test that ran and a test
      you can trust.</p>
  </div>

  <h3>Stopping early without paying for it</h3>
  <div class="holder">
    <div>
      <p>The always-valid confidence sequence excludes zero from
        <strong>look {seq_first}</strong> &mdash; {num(seq_n)} users, roughly
        {seq_first / len(DEMO['sequential_over_time']['looks']):.0%} of the way through
        the planned sample. The experiment could have been called there and saved the
        rest, and row&nbsp;5 of the table above is the evidence that doing so would not
        have inflated the false-positive rate.</p>
      <figure>
        {sequence_chart()}
        <figcaption>The always-valid 95% interval recomputed at all
          {len(DEMO['sequential_over_time']['looks'])} looks, faint while it still
          contains zero and solid once it does not. Intervals narrow as evidence
          accumulates, and unlike a fixed-horizon interval this one is valid at every
          one of them. Source: <code>reports/demo_experiment.json</code>.</figcaption>
      </figure>
    </div>
    <p class="note"><b>Read the shape, not the endpoint.</b> A fixed-horizon interval
      is only valid at the sample size you committed to in advance. This one is valid
      everywhere, which is why it starts so much wider.</p>
  </div>
</section>

<section>
  <h2><span class="no">03</span> The same engine on real data</h2>
  <div class="holder">
    <div>
      <p>Simulation proves the statistics. It does not prove the engine can handle data
        it did not generate. So the same code runs on the public Cookie&nbsp;Cats mobile-games
        experiment &mdash; {num(CC['n_players'])} players, testing whether moving the first
        progression gate from level&nbsp;30 to level&nbsp;40 helps retention &mdash; and
        reproduces the published, widely replicated conclusion.</p>
      <div class="tw">
        <table>
          <thead><tr>
            <th>Metric</th><th class="n">gate&nbsp;30</th><th class="n">gate&nbsp;40</th>
            <th class="n">Lift</th><th class="n">95% CI</th><th class="n">p</th><th>Read</th>
          </tr></thead>
          <tbody>
{cookie_rows()}
          </tbody>
          <caption>Source: <code>reports/cookie_cats_report.json</code>.</caption>
        </table>
      </div>
      <div class="verdict-block">
        <span class="tag">Decision</span>
        <p>Do not move the gate to level&nbsp;40. Day-7 retention regresses
          {pp(CC['metrics']['retention_7']['abs_effect'])}
          (p&nbsp;=&nbsp;{CC['metrics']['retention_7']['p_value']:.4f}); day-1 shows
          nothing conclusive. Keep gate&nbsp;30.</p>
      </div>
    </div>
    <p class="note"><b>The closest call on this page.</b> Cookie&nbsp;Cats has a mild
      sample-ratio imbalance &mdash; {num(srm['counts']['gate_30'])} against
      {num(srm['counts']['gate_40'])}, chi-square p&nbsp;=&nbsp;{srm['p_value']:.4f}.
      SplitLab passes it, because its SRM alarm is set at &alpha;&nbsp;=&nbsp;0.001
      following Microsoft&nbsp;ExP practice: real mismatches are rare, so a loose
      threshold cries wolf far more often than it catches a bug. At the conventional
      0.05 this dataset would fail. Worth saying out loud rather than leaving in
      the code.</p>
  </div>
</section>

<section>
  <h2><span class="no">04</span> What it decides, and what's underneath</h2>
  <p>The point of the statistics is a decision someone can act on. The engine folds
    every check into one verdict and shows its reasoning rather than a lone p-value.</p>
  <div class="verdict-block">
    <span class="tag">{DEMO['verdict'].replace('_', '&nbsp;')} &middot; demo experiment</span>
    <p>{DEMO['headline']}</p>
    <ul>
{chr(10).join(f'      <li>{r}</li>' for r in DEMO['rationale'])}
    </ul>
  </div>

  <figure class="wide">
    <img class="shot" src="dashboard.png" width="1425" height="1636"
      alt="The SplitLab dashboard: a ship verdict with its rationale, conversion and
      revenue-per-user cards with confidence intervals, an always-valid sequential
      chart, a Bayesian posterior, a conversion funnel, a segment table, and the four
      engine-validation figures.">
    <figcaption>The FastAPI dashboard the API serves. Charts are hand-drawn SVG &mdash;
      no charting library, no build step.</figcaption>
  </figure>

  <dl>
{chr(10).join(f'    <dt>{n}<code>{p}</code></dt>{chr(10)}    <dd>{d}</dd>' for n, p, d in LAYERS)}
  </dl>
</section>

<section>
  <h2><span class="no">05</span> Run it yourself</h2>
  <p>The dashboard is a FastAPI application, so it cannot be hosted on GitHub Pages
    &mdash; this page is the static report. Four commands reproduce everything above,
    including the figures in the table.</p>
<pre><span class="c"># the numbers on this page, from scratch</span>
pip install -r requirements.txt
py data/simulate.py --users 40000 --effect 0.25   <span class="c"># inject a known effect</span>
py eval/validate_engine.py --reps 1000 --n 40000  <span class="c"># -&gt; reports/validation.json</span>
py data/load_real.py                              <span class="c"># -&gt; Cookie Cats case study</span>
uvicorn backend.app:app                           <span class="c"># -&gt; the dashboard, :8000</span></pre>
  <p>An A/A sanity check is one flag away: <code>py data/simulate.py --effect 0.0</code>
    should produce <em>INCONCLUSIVE</em>, which is what a trustworthy engine returns
    when there is nothing there.</p>
  <dl>
{chr(10).join(f'    <dt>{k}</dt>{chr(10)}    <dd>{v}</dd>' for k, v in REFS)}
  </dl>
</section>

<footer>
  <span>Python &middot; FastAPI &middot; DuckDB &middot; NumPy &middot; SciPy &middot;
    vanilla&nbsp;JS&nbsp;+&nbsp;SVG</span>
  <span class="sp"><a href="{REPO}">Repository</a></span>
  <span><a href="{PORTFOLIO}">Portfolio</a></span>
</footer>

</div>
</body>
</html>
"""

OUT.write_text(HTML, encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)}  ({len(HTML.encode('utf-8')) / 1024:.1f} KB)")
print(f"  hero          {pct(V['sequential']['naive_peeking_fp_rate'])} vs "
      f"{pct(V['sequential']['msprt_fp_rate'])}")
print(f"  checks        {len(CHECKS)} rows")
print(f"  cookie cats   {num(CC['n_players'])} players, SRM p={srm['p_value']:.4f}")
print(f"  demo verdict  {DEMO['verdict']}")
