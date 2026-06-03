"""DDI Risk Explorer — product demo API (Phase 1 skeleton).

Local FastAPI app. Endpoints:
  GET  /health
  GET  /drugs/search?q=
  POST /risk/pair
  POST /risk/medication-list
  GET  /risk/report/{report_id}
  GET  /demo/pairs            (curated demo set)
  GET  /                      (dashboard shell)

Decision-support / pharmacovigilance triage ONLY. Not diagnostic. Not deployment-ready.
"""
from __future__ import annotations
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .schema import (DISCLAIMERS, MedicationListRequest, MedListResponse, PairRequest, RiskCard)
from .service import RiskService
from .demo_data import DEMO_PAIRS

HERE = Path(__file__).resolve().parent
app = FastAPI(title="DDI Risk Explorer (demo)",
              description="AI-assisted pharmacovigilance evidence review and DDI risk triage. "
                          "NOT a validated clinical decision system; not diagnostic; not deployment-ready.",
              version="0.2.0-demo")

_service: RiskService | None = None
_reports: dict[str, dict] = {}


def service() -> RiskService:
    global _service
    if _service is None:
        _service = RiskService()
    return _service


@app.get("/health", tags=["system"])
def health():
    svc = service()
    return {"status": "ok", "product": "DDI Risk Explorer (demo)", "version": "0.2.0-demo",
            "model_family": "RQ5 full-data no-drop", "default_model": "Stage 2 ASL",
            "label_space": "full reachable label set", "tail_preservation": True,
            "fulldata_model_loaded": svc.fulldata_loaded, "n_drugs": int(len(svc.inv)),
            "legacy_model_available": True, "disclaimers": DISCLAIMERS}


@app.get("/drugs/search", tags=["drugs"])
def drugs_search(q: str, limit: int = 15):
    return {"query": q, "results": service().search(q, limit)}


@app.post("/risk/pair", response_model=RiskCard, tags=["risk"])
def risk_pair(req: PairRequest):
    return service().risk_pair(req.drug_1, req.drug_2, top_k=req.top_k,
                               serious_rare_only=req.serious_rare_only, legacy_mode=req.legacy_mode)


@app.post("/risk/medication-list", response_model=MedListResponse, tags=["risk"])
def risk_med_list(req: MedicationListRequest):
    res = service().risk_med_list(req.drugs, top_k=req.top_k, legacy_mode=req.legacy_mode)
    _reports[res["report_id"]] = res
    return MedListResponse(report_id=res["report_id"], n_pairs=res["n_pairs"],
                           ranked_pairs=res["ranked_pairs"], summary=res["summary"])


@app.get("/risk/report/{report_id}", tags=["risk"])
def risk_report(report_id: str):
    res = _reports.get(report_id)
    if res is None:
        raise HTTPException(status_code=404, detail="report not found (in-memory; demo only)")
    return JSONResponse(content={"report_id": report_id, "summary": res["summary"],
                                 "ranked_pairs": [c.model_dump() for c in res["ranked_pairs"]],
                                 "warnings": DISCLAIMERS})


@app.get("/demo/pairs", tags=["demo"])
def demo_pairs():
    return {"curated_demo_pairs": DEMO_PAIRS,
            "product_claim": "AI-assisted pharmacovigilance evidence review and DDI risk triage",
            "note": "10-case industry demo set: corroborated serious-rare, flagged indication "
                    "confounding, thin-evidence, no-drop non-graph, recovered representation, "
                    "control-purity surprise, and common-label workload cases."}


@app.get("/demo/industry", tags=["demo"])
def industry_demo():
    p = HERE / "industry_demo_set_v0.json"
    if p.exists():
        return JSONResponse(content=__import__("json").loads(p.read_text()))
    return {"cases": [], "note": "industry_demo_set_v0.json not built"}


@app.get("/", response_class=HTMLResponse, tags=["ui"])
def dashboard():
    return (HERE / "static" / "index.html").read_text(encoding="utf-8")


# static assets (if any beyond index)
_static = HERE / "static"
if _static.exists():
    app.mount("/static", StaticFiles(directory=str(_static)), name="static")
