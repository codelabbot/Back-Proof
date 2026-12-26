"""Shared helpers for the BackProof multi-page Streamlit webapp."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.copilot import OpenAICompatibleCopilotClient, load_copilot_config  # noqa: E402
from src.llm_baseline import load_llm_config  # noqa: E402
from src.planner import load_planner_config, optimize_plan  # noqa: E402


def get_configs() -> tuple[Any, Any, Any]:
    """Load planner, copilot, and LLM configs fresh from config.yaml."""
    return (
        load_planner_config(ROOT / "config.yaml"),
        load_copilot_config(ROOT / "config.yaml"),
        load_llm_config(ROOT / "config.yaml", ROOT / ".env"),
    )


def get_llm_client(llm_cfg: Any) -> OpenAICompatibleCopilotClient | None:
    """Resolve LLM client from environment or Streamlit Cloud secrets."""
    secret_env_keys = ("LLM_API_KEY", "LLM_MODEL", "LLM_API_BASE_URL", "YOUTUBE_API_KEY")
    try:
        for key in secret_env_keys:
            if key not in os.environ and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass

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


def reset_approval() -> None:
    st.session_state.bp_approved = False
    st.session_state.bp_approved_at = None


def run_plan(planner_cfg: Any) -> None:
    """Run optimize_plan on current session candidates and store result."""
    if not st.session_state.bp_candidates:
        st.session_state.bp_plan = None
        return
    try:
        plan = optimize_plan(
            st.session_state.bp_candidates,
            planner_cfg,
            budget_inr=int(st.session_state.bp_budget),
            profile_name=str(st.session_state.bp_profile),
            solver_fn=st.session_state.bp_solver_override,
        )
        st.session_state.bp_plan = plan
        st.session_state.bp_plan_error = None
        st.session_state.bp_disagreement_text = None
    except ImportError as exc:
        st.session_state.bp_plan = None
        st.session_state.bp_plan_error = str(exc)


def read_text_optional(rel_path: str) -> str | None:
    path = ROOT / rel_path
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def read_json_optional(rel_path: str) -> dict[str, Any] | None:
    path = ROOT / rel_path
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None
