"""FastAPI entrypoint for BackProof (serve with: uvicorn api.main:app --reload --port 8000)."""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ApprovePlanRequest,
    BriefParseRequest,
    ChatRequest,
    ExplainDisagreementsRequest,
    LoginRequest,
    PlanRequest,
    RegisterRequest,
    SavePlanRequest,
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
from api.store import (
    delete_user_plan,
    get_user_by_token,
    get_user_plan,
    list_user_plans,
    login_user,
    logout_token,
    register_user,
    save_user_plan,
)
from src.copilot import NumberGuardError

app = FastAPI(
    title="BackProof API",
    version="0.1.0",
    description="Auditable creator spending planner API powered by Python ML, OR-Tools CP-SAT, SQLite auth, and a placeholder-guarded LLM copilot.",
)

cors_origins_env = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

_AUTH_RATE_WINDOW_SECONDS = 60.0
_AUTH_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_AUTH_LOCK = threading.Lock()
_NO_STORE_PREFIXES = ("/auth/", "/workspace/", "/plan/approve", "/reproduce")


def _reset_rate_limits() -> None:
    """Clear in-memory auth rate limit buckets (used by unit tests)."""
    with _AUTH_LOCK:
        _AUTH_BUCKETS.clear()


def _enforce_auth_rate_limit(request: Request) -> None:
    limit = int(os.environ.get("BACKPROOF_AUTH_RATE_LIMIT", "20"))
    if limit <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _AUTH_LOCK:
        bucket = _AUTH_BUCKETS[client_ip]
        while bucket and (now - bucket[0]) > _AUTH_RATE_WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Too many authentication attempts. Please wait a minute and try again.",
            )
        bucket.append(now)


@app.middleware("http")
async def add_security_headers(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if request.url.path.startswith(_NO_STORE_PREFIXES):
        response.headers["Cache-Control"] = "no-store"
    return response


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
def reproduce(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _require_user(authorization)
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
def approve(
    req: ApprovePlanRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    user = _require_user(authorization)
    try:
        return approve_plan_action(req.plan, approved_by=user)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/usage")
def usage() -> dict[str, Any]:
    return get_usage_logs()


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _require_user(authorization: str | None) -> dict[str, Any]:
    user = get_user_by_token(_extract_bearer(authorization))
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user


@app.post("/auth/register")
def auth_register(req: RegisterRequest, request: Request) -> dict[str, Any]:
    _enforce_auth_rate_limit(request)
    try:
        return register_user(req.email, req.password, req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/auth/login")
def auth_login(req: LoginRequest, request: Request) -> dict[str, Any]:
    _enforce_auth_rate_limit(request)
    try:
        return login_user(req.email, req.password)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.post("/auth/logout")
def auth_logout(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    logout_token(_extract_bearer(authorization))
    return {"logged_out": True}


@app.get("/auth/me")
def auth_me(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    return {"user": _require_user(authorization)}


@app.get("/workspace/plans")
def workspace_list_plans(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user = _require_user(authorization)
    return {"plans": list_user_plans(user["id"])}


@app.post("/workspace/plans")
def workspace_save_plan(
    req: SavePlanRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    user = _require_user(authorization)
    saved = save_user_plan(
        user["id"],
        title=req.title,
        brief_text=req.brief_text,
        parsed_brief=req.parsed_brief,
        budget_inr=req.budget_inr,
        profile=req.profile,
        candidates=req.candidates,
        plan=req.plan,
        approved_at_utc=req.approved_at_utc,
    )
    return {"saved": saved}


@app.get("/workspace/plans/{plan_id}")
def workspace_get_plan(plan_id: int, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user = _require_user(authorization)
    item = get_user_plan(user["id"], plan_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Saved plan not found.")
    return {"saved": item}


@app.delete("/workspace/plans/{plan_id}")
def workspace_delete_plan(plan_id: int, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user = _require_user(authorization)
    deleted = delete_user_plan(user["id"], plan_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Saved plan not found.")
    return {"deleted": True, "id": plan_id}
