"""FastAPI app: REST API over the experimentation engine + static dashboard.

Endpoints (all read-only over the DuckDB store):

    GET /api/experiments                       list experiments + headline result
    GET /api/experiments/{key}                 config + full analysis battery
    GET /api/experiments/{key}/funnel          per-variant funnel
    GET /api/experiments/{key}/cohort          cohort retention curves
    GET /api/experiments/{key}/segments        segment breakdown (?dimension=)
    GET /api/experiments/{key}/sequential      mSPRT over time (?looks=)
    GET /api/experiments/{key}/report          ship / no-ship decision report
    GET /api/validation                        persisted engine-validation results

The dashboard (frontend/) is served at /.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import analyze, db
from .analysis.cohort import cohort_retention
from .analysis.funnel import funnel
from .analysis.segments import segment_breakdown
from .report import decision_report

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
REPORTS = Path(__file__).resolve().parents[1] / "reports"

app = FastAPI(title="SplitLab", description="A self-built experimentation platform.")


@app.get("/api/experiments")
def list_experiments():
    con = db.connect(read_only=True)
    try:
        rows = con.execute(
            "SELECT experiment_key, name, hypothesis, primary_metric, status, start_ts, end_ts "
            "FROM experiments ORDER BY created_ts"
        ).fetchall()
        out = []
        for key, name, hypothesis, metric, status, start, end in rows:
            res = analyze.analyze(key, con=con)
            conv = res["frequentist"]["conversion"]
            out.append({
                "experiment_key": key, "name": name, "hypothesis": hypothesis,
                "primary_metric": metric, "status": status,
                "start_ts": str(start), "end_ts": str(end),
                "abs_effect": conv["abs_effect"], "rel_effect": conv["rel_effect"],
                "p_value": conv["p_value"], "significant": conv["significant"],
                "n": res["n"],
            })
        return out
    finally:
        con.close()


def _guard(key: str, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/experiments/{key}")
def experiment_analysis(key: str):
    return _guard(key, analyze.analyze, key)


@app.get("/api/experiments/{key}/funnel")
def experiment_funnel(key: str):
    return funnel(key)


@app.get("/api/experiments/{key}/cohort")
def experiment_cohort(key: str, max_weeks: int = 6):
    return cohort_retention(key, max_weeks=max_weeks)


@app.get("/api/experiments/{key}/segments")
def experiment_segments(key: str, dimension: str = "device"):
    return _guard(key, segment_breakdown, key, dimension)


@app.get("/api/experiments/{key}/sequential")
def experiment_sequential(key: str, looks: int = 20):
    return analyze.sequential_over_time(key, n_looks=looks)


@app.get("/api/experiments/{key}/report")
def experiment_report(key: str):
    return _guard(key, decision_report, key)


@app.get("/api/validation")
def validation():
    path = REPORTS / "validation.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="run eval/validate_engine.py first")
    return json.loads(path.read_text())


# --- static dashboard -------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
