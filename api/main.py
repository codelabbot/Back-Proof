"""FastAPI entrypoint for BackProof (serve with: uvicorn api.main:app --reload --port 8000)."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ApprovePlanRequest,
    BriefParseRequest,
    ChatRequest,
    ExplainDisagreementsRequest,
    PlanRequest,
)
from api.service import (
    approve_plan_action,
    build_plan_action,
    chat_action,
    explain_disagreements_action,
    get_artifacts_status,
    get_health,
    get_public_config,
    get_report_content,
    get_usage_logs,
    parse_brief_action,
    run_reproduce_action,
)
from src.copilot import NumberGuardError

app = FastAPI(
    title="BackProof API",
    version="0.1.0",
    description="Creator spending planner API (ML + OR-Tools + placeholder-guarded copilot). No Streamlit.",
)

cors_origins_env = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    return get_health()


@app.get("/config")
def config() -> dict[str, Any]:
    return get_public_config()


@app.get("/artifacts")
def artifacts() -> dict[str, Any]:
    return get_artifacts_status()


@app.get("/reports/{name}")
def report(name: str) -> dict[str, Any]:
    try:
        return get_report_content(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/reproduce")
def reproduce() -> dict[str, Any]:
    return run_reproduce_action()


@app.post("/brief/parse")
def parse_brief(req: BriefParseRequest) -> dict[str, Any]:
    try:
        return parse_brief_action(req.brief_text, persist_log=True)
    except NumberGuardError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/plan")
def create_plan(req: PlanRequest) -> dict[str, Any]:
    try:
        return build_plan_action(
            req.candidates,
            budget_inr=req.budget_inr,
            profile_name=req.profile,
        )
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/plan/disagreements/explain")
def explain(req: ExplainDisagreementsRequest) -> dict[str, Any]:
    try:
        return explain_disagreements_action(req.plan, persist_log=True)
    except NumberGuardError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    try:
        return chat_action(
            req.message,
            candidates=req.candidates,
            current_plan=req.current_plan,
            current_budget_inr=req.current_budget_inr,
            current_profile=req.current_profile,
            persist_log=True,
        )
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except NumberGuardError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/plan/approve")
def approve(req: ApprovePlanRequest) -> dict[str, Any]:
    try:
        return approve_plan_action(req.plan)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/usage")
def usage() -> dict[str, Any]:
    return get_usage_logs()
