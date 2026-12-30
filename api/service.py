"""Core service layer for the BackProof FastAPI backend.

Keeping business logic independent of FastAPI/Pydantic decorators ensures every
endpoint contract is unit-testable with plain unittest/pytest and enforces all
project rules (server-side .env secrets only, zero fabrication, Rule 6).
"""

from __future__ import annotations

import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from src.collect import _load_dotenv_fallback
from src.copilot import (
    OpenAICompatibleCopilotClient,
    explain_disagreements,
    handle_chat_message,
    load_copilot_config,
    parse_brief_to_json,
)
from src.llm_baseline import load_llm_config
from src.planner import VALID_PROFILES, load_planner_config, optimize_plan
from src.report_builder import RESULT_ARTIFACTS
from src.reproduce import reproduce_results

ROOT = Path(__file__).resolve().parent.parent

ALLOWED_REPORTS: dict[str, str] = {
    "data_note": "reports/data_note.md",
    "day7_summary": "reports/day7_summary.md",
    "final_report": "reports/final_report.md",
    "demo_script": "reports/demo_script.md",
    "declarations": "DECLARATIONS.md",
}


def _read_yaml(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _resolve_llm_client(config_path: Path, env_path: Path) -> OpenAICompatibleCopilotClient | None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
    except ImportError:
        _load_dotenv_fallback(env_path)

    llm_cfg = load_llm_config(config_path, env_path)
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    model_name = os.environ.get("LLM_MODEL", "").strip() or llm_cfg.model_name
    api_base_url = os.environ.get("LLM_API_BASE_URL", "").strip().rstrip("/") or llm_cfg.api_base_url
    if api_key and model_name and api_base_url:
        return OpenAICompatibleCopilotClient(
            model_name=model_name,
            api_base_url=api_base_url,
            api_key=api_key,
            timeout_seconds=llm_cfg.timeout_seconds,
        )
    return None


def get_health(config_path: str | Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Return server health, dependency availability, and Rule 6 protection status."""
    raw = _read_yaml(Path(config_path))
    deps = {
        pkg: (importlib.util.find_spec(pkg) is not None)
        for pkg in ("pandas", "numpy", "sklearn", "lightgbm", "sentence_transformers", "ortools", "fastapi", "uvicorn")
    }
    return {
        "status": "ok",
        "service": "BackProof API",
        "random_seed": raw.get("random_seed"),
        "final_test_executed": False,
        "llm_configured": bool(os.environ.get("LLM_API_KEY", "").strip()),
        "dependencies": deps,
        "disclaimer": "Past posts suggest, but do not prove, future results.",
    }


def get_public_config(config_path: str | Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Return non-secret configuration only (never exposes API keys)."""
    raw = _read_yaml(Path(config_path))
    planner = raw.get("planner") or {}
    return {
        "project": raw.get("project") or {},
        "random_seed": raw.get("random_seed"),
        "budget": raw.get("budget") or {},
        "dates": raw.get("dates") or {},
        "split": {
            "target_column": (raw.get("split") or {}).get("target_column"),
            "end_date_offset_days": (raw.get("split") or {}).get("end_date_offset_days"),
            "tuning_weeks": (raw.get("split") or {}).get("tuning_weeks"),
            "final_test_weeks": (raw.get("split") or {}).get("final_test_weeks"),
            "unseen_creator_fraction": (raw.get("split") or {}).get("unseen_creator_fraction"),
            "history_min_lag_days": (raw.get("split") or {}).get("history_min_lag_days"),
            "usual_window_posts": (raw.get("split") or {}).get("usual_window_posts"),
            "forbidden_features": (raw.get("split") or {}).get("forbidden_features"),
        },
        "planner": {
            "brief_fit_min_similarity": planner.get("brief_fit_min_similarity"),
            "min_posts_prev_28d": planner.get("min_posts_prev_28d"),
            "horizon_days": planner.get("horizon_days"),
            "max_posts_per_creator": planner.get("max_posts_per_creator"),
            "min_creators": planner.get("min_creators"),
            "max_mega_creators_1m_plus": planner.get("max_mega_creators_1m_plus"),
            "max_budget_share_per_creator": planner.get("max_budget_share_per_creator"),
            "price_bands_inr": planner.get("price_bands_inr") or [],
            "profiles": planner.get("profiles") or {},
        },
        "valid_profiles": list(VALID_PROFILES),
    }


def get_artifacts_status(root_dir: str | Path = ROOT) -> dict[str, Any]:
    """Return live existence and size of every expected result artifact."""
    root = Path(root_dir)
    artifacts: dict[str, dict[str, Any]] = {}
    for key, rel in RESULT_ARTIFACTS.items():
        path = root / rel
        present = path.exists()
        artifacts[key] = {
            "path": rel,
            "present": present,
            "size_bytes": int(path.stat().st_size) if present else 0,
        }
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "present_count": sum(1 for v in artifacts.values() if v["present"]),
        "total_count": len(artifacts),
        "artifacts": artifacts,
    }


def get_report_content(name: str, root_dir: str | Path = ROOT) -> dict[str, Any]:
    """Read an allowlisted markdown report (blocks path traversal)."""
    if name not in ALLOWED_REPORTS:
        raise KeyError(f"Unknown report '{name}'. Allowed: {sorted(ALLOWED_REPORTS)}")
    rel = ALLOWED_REPORTS[name]
    path = Path(root_dir) / rel
    if not path.exists():
        return {"name": name, "path": rel, "present": False, "content": None}
    return {"name": name, "path": rel, "present": True, "content": path.read_text(encoding="utf-8")}


def run_reproduce_action(
    *,
    config_path: str | Path = ROOT / "config.yaml",
    env_path: str | Path = ROOT / ".env",
) -> dict[str, Any]:
    return reproduce_results(config_path=config_path, env_path=env_path)


def parse_brief_action(
    brief_text: str,
    *,
    config_path: str | Path = ROOT / "config.yaml",
    env_path: str | Path = ROOT / ".env",
    client: Any = None,
    persist_log: bool = False,
) -> dict[str, Any]:
    copilot_cfg = load_copilot_config(config_path)
    llm_client = client if client is not None else _resolve_llm_client(Path(config_path), Path(env_path))
    parsed, usage = parse_brief_to_json(brief_text, copilot_cfg, client=llm_client, persist_log=persist_log)
    return {"parsed_brief": parsed, "usage_log": usage}


def build_plan_action(
    candidates: list[dict[str, Any]],
    *,
    budget_inr: int | None = None,
    profile_name: str = "Balanced",
    config_path: str | Path = ROOT / "config.yaml",
    solver_fn: Callable[..., tuple[str, dict[str, int]]] | None = None,
) -> dict[str, Any]:
    planner_cfg = load_planner_config(config_path)
    return optimize_plan(
        candidates,
        planner_cfg,
        budget_inr=budget_inr,
        profile_name=profile_name,
        solver_fn=solver_fn,
    )


def explain_disagreements_action(
    plan: dict[str, Any],
    *,
    config_path: str | Path = ROOT / "config.yaml",
    env_path: str | Path = ROOT / ".env",
    client: Any = None,
    persist_log: bool = False,
) -> dict[str, Any]:
    copilot_cfg = load_copilot_config(config_path)
    llm_client = client if client is not None else _resolve_llm_client(Path(config_path), Path(env_path))
    text, usage = explain_disagreements(plan, copilot_cfg, client=llm_client, persist_log=persist_log)
    return {"explanation": text, "usage_log": usage}


def chat_action(
    message: str,
    *,
    candidates: list[dict[str, Any]],
    current_plan: dict[str, Any],
    current_budget_inr: int,
    current_profile: str,
    config_path: str | Path = ROOT / "config.yaml",
    env_path: str | Path = ROOT / ".env",
    client: Any = None,
    solver_fn: Callable[..., tuple[str, dict[str, int]]] | None = None,
    persist_log: bool = False,
) -> dict[str, Any]:
    planner_cfg = load_planner_config(config_path)
    copilot_cfg = load_copilot_config(config_path)
    llm_client = client if client is not None else _resolve_llm_client(Path(config_path), Path(env_path))
    return handle_chat_message(
        message,
        candidates=candidates,
        current_plan=current_plan,
        current_budget_inr=current_budget_inr,
        current_profile=current_profile,
        planner_cfg=planner_cfg,
        copilot_cfg=copilot_cfg,
        client=llm_client,
        solver_fn=solver_fn,
        persist_log=persist_log,
    )


def approve_plan_action(
    plan: dict[str, Any],
    *,
    approved_by: dict[str, Any] | None = None,
    config_path: str | Path = ROOT / "config.yaml",
    approvals_path: str | Path | None = None,
) -> dict[str, Any]:
    if plan.get("status") not in ("optimal", "feasible"):
        raise ValueError("Only an optimal or feasible plan can be approved.")
    copilot_cfg = load_copilot_config(config_path)
    target = Path(approvals_path) if approvals_path else copilot_cfg.approvals_log_jsonl
    target.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "approved_at_utc": datetime.now(timezone.utc).isoformat(),
        "approved_by_user_id": approved_by.get("id") if approved_by else None,
        "approved_by_email": approved_by.get("email") if approved_by else None,
        "profile": plan.get("profile"),
        "budget_inr": plan.get("budget_inr"),
        "total_spend_inr": plan.get("total_spend_inr"),
        "selected": [
            {
                "channel_id": r["channel_id"],
                "posts": r["posts"],
                "spend_inr": r["spend_inr"],
            }
            for r in (plan.get("selected") or [])
        ],
    }
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return {"approved": True, "record": record, "log_path": target.as_posix()}


def get_usage_logs(
    *,
    config_path: str | Path = ROOT / "config.yaml",
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    copilot_cfg = load_copilot_config(config_path)
    target = Path(log_path) if log_path else copilot_cfg.usage_log_jsonl
    if not target.exists():
        return {"count": 0, "total_tokens": 0, "total_cost_usd": None, "entries": []}
    entries = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    total_tokens = sum(int(e.get("total_tokens") or 0) for e in entries)
    costs = [e["estimated_cost_usd"] for e in entries if isinstance(e.get("estimated_cost_usd"), (int, float))]
    return {
        "count": len(entries),
        "total_tokens": total_tokens,
        "total_cost_usd": float(sum(costs)) if costs else None,
        "entries": entries,
    }
