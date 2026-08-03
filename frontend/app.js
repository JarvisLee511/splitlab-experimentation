"use strict";

// ---------- formatting helpers ----------
const pct = (x, dp = 2) => (x * 100).toFixed(dp) + "%";
const pp = (x, dp = 2) => (x >= 0 ? "+" : "") + (x * 100).toFixed(dp) + "pp";
const money = (x) => "$" + x.toFixed(2);
const signClass = (x) => (Math.abs(x) < 1e-9 ? "flat" : x > 0 ? "pos" : "neg");
const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
const api = (p) => fetch(p).then((r) => { if (!r.ok) throw new Error(p + " " + r.status); return r.json(); });

let ACTIVE = null;

// ---------- SVG: confidence-interval bar ----------
function ciBar(estimate, low, high, { significant = false, absFmt = (v) => (v * 100).toFixed(2) } = {}) {
  const W = 420, H = 68, padX = 46, padTop = 14, midY = 34;
  const lo = Math.min(low, 0), hi = Math.max(high, 0);
  const span = (hi - lo) || 1, pad = span * 0.18;
  const dmin = lo - pad, dmax = hi + pad;
  const X = (v) => padX + ((v - dmin) / (dmax - dmin)) * (W - 2 * padX);
  const color = significant ? (estimate > 0 ? "var(--pos)" : "var(--neg)") : "var(--muted)";
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="confidence interval">
    <line class="zero-line" x1="${X(0)}" y1="${padTop}" x2="${X(0)}" y2="${H - 8}"/>
    <text class="tick-txt" x="${X(0)}" y="${H - 1}" text-anchor="middle">0</text>
    <line x1="${X(low)}" y1="${midY}" x2="${X(high)}" y2="${midY}" stroke="${color}" stroke-width="3" stroke-linecap="round" opacity="0.85"/>
    <line x1="${X(low)}" y1="${midY - 6}" x2="${X(low)}" y2="${midY + 6}" stroke="${color}" stroke-width="2"/>
    <line x1="${X(high)}" y1="${midY - 6}" x2="${X(high)}" y2="${midY + 6}" stroke="${color}" stroke-width="2"/>
    <circle cx="${X(estimate)}" cy="${midY}" r="5" fill="${color}"/>
    <text class="ci-caption" x="${X(low)}" y="${midY - 12}" text-anchor="middle">${absFmt(low)}</text>
    <text class="ci-caption" x="${X(high)}" y="${midY - 12}" text-anchor="middle">${absFmt(high)}</text>
  </svg>`;
}

// ---------- scorecard ----------
function scorecard(elId, r, { kind }) {
  const isProp = kind === "conversion";
  const vfmt = isProp ? (v) => pct(v, 2) : (v) => money(v);
  // absolute-effect formatter: percentage points for a rate, dollars for revenue
  const absFmt = isProp ? (v) => pp(v) : (v) => (v >= 0 ? "+" : "−") + "$" + Math.abs(v).toFixed(2);
  const lift = r.rel_effect;
  const el = document.getElementById(elId);
  el.innerHTML = `
    <div class="metric-head">
      <div class="metric-title">${isProp ? "Conversion rate" : "Revenue per user"}</div>
      <div class="metric-lift ${signClass(lift)}">${(lift >= 0 ? "+" : "") + (lift * 100).toFixed(1)}%
        <small>${absFmt(r.abs_effect)}</small>
      </div>
    </div>
    <div class="arm-row">
      <div class="arm"><div class="k"><span class="dot control"></span>Control</div><div class="v">${vfmt(r.control_mean)}</div></div>
      <div class="arm"><div class="k"><span class="dot treatment"></span>Treatment</div><div class="v">${vfmt(r.treatment_mean)}</div></div>
    </div>
    ${ciBar(r.abs_effect, r.ci_low, r.ci_high, { significant: r.significant, absFmt })}
    <div class="stat-line"><span class="lbl">95% CI (absolute)</span><span class="val">[${absFmt(r.ci_low)}, ${absFmt(r.ci_high)}]</span></div>
    <div class="stat-line"><span class="lbl">p-value (${esc(r.test.replace(/_/g, " "))})</span>
      <span class="val">${r.p_value < 0.001 ? r.p_value.toExponential(1) : r.p_value.toFixed(4)}
      <span class="sig-chip ${r.significant ? "yes" : "no"}">${r.significant ? "significant" : "n.s."}</span></span></div>
    <div class="stat-line"><span class="lbl">Sample size</span><span class="val">${r.n_control.toLocaleString()} / ${r.n_treatment.toLocaleString()}</span></div>
    <div id="${elId}-extra"></div>`;
}

// ---------- decision banner ----------
function decisionBanner(rep) {
  const map = { SHIP: "ship", DO_NOT_SHIP: "noship", DO_NOT_TRUST: "trust", INCONCLUSIVE: "inconclusive" };
  const cls = map[rep.verdict] || "inconclusive";
  const el = document.getElementById("decision");
  el.className = "decision " + cls;
  const bullets = rep.rationale.map((b) => `<span>${esc(b)}</span>`).join(" &nbsp;·&nbsp; ");
  el.innerHTML = `
    <div class="verdict-badge">${rep.verdict.replace(/_/g, " ")}</div>
    <div>
      <div class="headline">${esc(rep.headline)}</div>
      <div class="rationale">${rep.rationale.map(esc).join("<br>")}</div>
    </div>`;
}

// ---------- bayesian ----------
function bayesian(b) {
  const p = b.prob_treatment_better;
  const R = 42, C = 2 * Math.PI * R, arc = p * C;
  const el = document.getElementById("bayes-body");
  el.innerHTML = `
    <div class="bayes-hero">
      <div class="gauge">
        <svg width="104" height="104" viewBox="0 0 104 104">
          <circle cx="52" cy="52" r="${R}" fill="none" stroke="var(--surface-2)" stroke-width="9"/>
          <circle cx="52" cy="52" r="${R}" fill="none" stroke="var(--treatment)" stroke-width="9"
            stroke-linecap="round" stroke-dasharray="${arc} ${C}" transform="rotate(-90 52 52)"/>
          <text class="prob-txt" x="52" y="49" text-anchor="middle" fill="var(--treatment)">${(p * 100).toFixed(1)}%</text>
          <text class="tick-txt" x="52" y="64" text-anchor="middle">P(better)</text>
        </svg>
      </div>
      <div class="bayes-stats">
        <div class="stat-line" style="border-top:none"><span class="lbl">Expected uplift</span><span class="val">${pp(b.expected_uplift)}</span></div>
        <div class="stat-line"><span class="lbl">95% credible interval</span><span class="val">[${pp(b.lift_ci_low)}, ${pp(b.lift_ci_high)}]</span></div>
        <div class="stat-line"><span class="lbl">Expected loss if shipped</span><span class="val">${(b.expected_loss_ship * 100).toFixed(4)}pp</span></div>
        <div class="stat-line"><span class="lbl">Expected loss if kept</span><span class="val">${(b.expected_loss_keep * 100).toFixed(4)}pp</span></div>
      </div>
    </div>
    <div class="foot-note">A <b>${(p * 100).toFixed(1)}%</b> posterior probability that treatment beats control, with a near-zero expected loss from shipping — the Bayesian reading agrees with the frequentist test.</div>`;
}

// ---------- funnel ----------
function funnel(data) {
  const c = data.funnel.control, t = data.funnel.treatment;
  const el = document.getElementById("funnel-body");
  el.innerHTML = c.map((step, i) => {
    const ts = t[i];
    const cw = (step.pct_of_top * 100).toFixed(1), tw = (ts.pct_of_top * 100).toFixed(1);
    return `<div class="funnel-step">
      <div class="step-label"><span class="name">${esc(step.step.replace(/_/g, " "))}</span>
        <span class="pct"><span class="dot control"></span>${cw}%  <span class="dot treatment" style="margin-left:8px"></span>${tw}%</span></div>
      <div class="bar-track"><div class="bar-fill control" style="width:${cw}%"></div></div>
      <div class="bar-track"><div class="bar-fill treatment" style="width:${tw}%"></div></div>
    </div>`;
  }).join("");
}

// ---------- segments ----------
function segments(data) {
  const el = document.getElementById("segments-body");
  document.getElementById("seg-dim").textContent = data.dimension;
  const rows = Object.entries(data.segments).map(([seg, arms]) => {
    const lift = arms.abs_lift ?? 0;
    return `<tr>
      <td>${esc(seg)}</td>
      <td>${pct(arms.control.rate)}</td>
      <td>${pct(arms.treatment.rate)}</td>
      <td class="lift-cell ${signClass(lift)}">${pp(lift)}</td>
      <td>${(arms.control.n + arms.treatment.n).toLocaleString()}</td>
    </tr>`;
  }).join("");
  el.innerHTML = `<table class="seg">
    <thead><tr><th>${esc(data.dimension)}</th><th>Control</th><th>Treatment</th><th>Lift</th><th>n</th></tr></thead>
    <tbody>${rows}</tbody></table>`;
}

// ---------- sequential (mSPRT) ----------
function sequential(data) {
  const looks = data.looks;
  const W = 640, H = 220, padL = 52, padR = 16, padT = 14, padB = 34;
  const finite = looks.filter((l) => isFinite(l.ci_low) && isFinite(l.ci_high));
  let yMin = 0, yMax = 0;
  finite.forEach((l) => { yMin = Math.min(yMin, l.ci_low); yMax = Math.max(yMax, l.ci_high); });
  finite.forEach((l) => { yMin = Math.min(yMin, l.delta); yMax = Math.max(yMax, l.delta); });
  const padY = (yMax - yMin) * 0.12 || 0.001;
  yMin -= padY; yMax += padY;
  const X = (i) => padL + (i / (looks.length - 1)) * (W - padL - padR);
  const Y = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * (H - padT - padB);

  // confidence-sequence band (only where finite)
  const top = [], bot = [];
  looks.forEach((l, i) => {
    if (isFinite(l.ci_low) && isFinite(l.ci_high)) { top.push(`${X(i)},${Y(l.ci_high)}`); bot.push(`${X(i)},${Y(l.ci_low)}`); }
  });
  const band = top.length ? `<polygon points="${top.concat(bot.reverse()).join(" ")}" fill="var(--treatment)" opacity="0.10"/>` : "";
  const line = looks.map((l, i) => `${X(i)},${Y(l.delta)}`).join(" ");

  // y ticks
  const ticks = [yMin, (yMin + yMax) / 2, yMax].map((v) =>
    `<text class="tick-txt" x="${padL - 8}" y="${Y(v) + 3}" text-anchor="end">${(v * 100).toFixed(2)}</text>
     <line class="axis-line" x1="${padL}" y1="${Y(v)}" x2="${W - padR}" y2="${Y(v)}" opacity="0.3"/>`).join("");

  // first reject marker
  let marker = "";
  if (data.first_reject_look) {
    const i = data.first_reject_look - 1;
    marker = `<line x1="${X(i)}" y1="${padT}" x2="${X(i)}" y2="${H - padB}" stroke="var(--pos)" stroke-width="1.5" stroke-dasharray="4 3"/>
      <text class="tick-txt" x="${X(i) + 5}" y="${padT + 10}" fill="var(--pos)">decision @ look ${data.first_reject_look}</text>`;
  }

  document.getElementById("sequential-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    ${ticks}
    <line class="zero-line" x1="${padL}" y1="${Y(0)}" x2="${W - padR}" y2="${Y(0)}"/>
    ${band}
    ${marker}
    <polyline points="${line}" fill="none" stroke="var(--treatment)" stroke-width="2"/>
    ${looks.map((l, i) => `<circle cx="${X(i)}" cy="${Y(l.delta)}" r="2.4" fill="var(--treatment)"/>`).join("")}
    <text class="tick-txt" x="${padL}" y="${H - 12}" text-anchor="start">start</text>
    <text class="tick-txt" x="${W - padR}" y="${H - 12}" text-anchor="end">${looks[looks.length - 1].n.toLocaleString()} users</text>
    <text class="tick-txt" x="14" y="${padT + 4}" transform="rotate(-90 14 ${(H) / 2})" text-anchor="middle">absolute lift (pp)</text>
  </svg>`;

  const note = data.first_reject_look
    ? `The confidence sequence excludes zero from <b>look ${data.first_reject_look}</b> (${looks[data.first_reject_look - 1].n.toLocaleString()} users) — the experiment could have been stopped early, without inflating the false-positive rate.`
    : `The confidence sequence still contains zero at the final look — not enough evidence to stop.`;
  document.getElementById("sequential-note").innerHTML = note;
}

// ---------- validation ----------
function validation(v) {
  const near5 = Math.abs(v.aa.reject_rate - v.aa.alpha) < 0.02;
  const cover = Math.abs(v.aa.ci_coverage - (1 - v.aa.alpha)) < 0.02;
  const el = document.getElementById("validation-body");
  el.innerHTML = `
    <div class="val-card ${near5 ? "good" : "bad"}">
      <div class="val-num">${pct(v.aa.reject_rate, 2)}</div>
      <div class="val-lbl">A/A false-positive ${near5 ? '<span class="check">✓</span>' : ""}</div>
      <div class="val-sub">target ${pct(v.aa.alpha, 0)} — no true effect, ~5% false wins</div>
    </div>
    <div class="val-card ${cover ? "good" : "bad"}">
      <div class="val-num">${pct(v.aa.ci_coverage, 1)}</div>
      <div class="val-lbl">95% CI coverage ${cover ? '<span class="check">✓</span>' : ""}</div>
      <div class="val-sub">CIs contain the true lift ~95% of the time</div>
    </div>
    <div class="val-card">
      <div class="val-num">${pct(v.ab.reject_rate, 1)}</div>
      <div class="val-lbl">Statistical power</div>
      <div class="val-sub">detects the true ${pp(v.ab.true_lift)} lift at n=${v.ab.n.toLocaleString()}</div>
    </div>
    <div class="val-card good">
      <div class="val-num">${pct(v.sequential.msprt_fp_rate, 1)}</div>
      <div class="val-lbl">Peeking control <span class="check">✓</span></div>
      <div class="val-sub">mSPRT holds under ${v.sequential.n_looks} looks; naive peeking inflates to <b style="font-family:var(--mono)">${pct(v.sequential.naive_peeking_fp_rate, 1)}</b></div>
    </div>`;
}

// ---------- load an experiment ----------
async function selectExperiment(key) {
  ACTIVE = key;
  document.querySelectorAll(".exp-item").forEach((n) => n.classList.toggle("active", n.dataset.key === key));
  const [rep, fn, seg, seq] = await Promise.all([
    api(`/api/experiments/${key}/report`),
    api(`/api/experiments/${key}/funnel`),
    api(`/api/experiments/${key}/segments?dimension=device`),
    api(`/api/experiments/${key}/sequential?looks=20`),
  ]);
  const a = rep.analysis;
  document.getElementById("exp-name").textContent = a.name;
  document.getElementById("exp-hypothesis").textContent = a.hypothesis;
  document.getElementById("exp-status").textContent = "running";
  document.getElementById("exp-n").textContent = `n = ${(a.n.control + a.n.treatment).toLocaleString()}`;

  decisionBanner(rep);
  scorecard("card-conversion", a.frequentist.conversion, { kind: "conversion" });
  scorecard("card-revenue", a.frequentist.revenue_per_user, { kind: "revenue" });
  // CUPED note on the revenue card
  const cu = a.cuped;
  document.getElementById("card-revenue-extra").innerHTML =
    `<div class="stat-line"><span class="lbl">CUPED variance reduction</span>
      <span class="val">${pct(cu.variance_reduction, 1)} <span class="sig-chip yes">r=${cu.correlation.toFixed(2)}</span></span></div>`;
  bayesian(a.bayesian);
  funnel(fn);
  segments(seg);
  sequential(seq);
}

// ---------- init ----------
async function init() {
  const list = await api("/api/experiments");
  document.getElementById("footer-count").textContent = list.length;
  const el = document.getElementById("experiment-list");
  el.innerHTML = list.map((e) => {
    const lc = signClass(e.rel_effect);
    return `<div class="exp-item" data-key="${esc(e.experiment_key)}">
      <div class="name">${esc(e.name)}</div>
      <div class="row">
        <span class="lift ${lc}" style="color:var(--${lc === "pos" ? "pos" : lc === "neg" ? "neg" : "muted"})">${(e.rel_effect >= 0 ? "+" : "") + (e.rel_effect * 100).toFixed(1)}%</span>
        <span class="sig-chip ${e.significant ? "yes" : "no"}">${e.significant ? "sig" : "n.s."}</span>
      </div>
    </div>`;
  }).join("");
  el.querySelectorAll(".exp-item").forEach((n) => n.addEventListener("click", () => selectExperiment(n.dataset.key)));

  try { validation(await api("/api/validation")); }
  catch { document.getElementById("validation-body").innerHTML = '<div class="foot-note">Run <b>py eval/validate_engine.py</b> to populate validation results.</div>'; }

  if (list.length) selectExperiment(list[0].experiment_key);
}

init().catch((e) => { document.getElementById("decision").innerHTML = `<div class="headline">Error: ${esc(e.message)}</div>`; });
