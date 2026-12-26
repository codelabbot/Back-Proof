"""BackProof multi-page Streamlit web application entrypoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.ui_helpers import get_configs, get_llm_client, reset_approval, run_plan  # noqa: E402
from src.planner import VALID_PROFILES  # noqa: E402

st.set_page_config(
    page_title="BackProof — Creator spending planner",
    page_icon=":material/analytics:",
    layout="wide",
)

planner_cfg, copilot_cfg, llm_cfg = get_configs()

# Shared session state initialized once
if "bp_candidates" not in st.session_state:
    st.session_state.bp_candidates = []
if "bp_plan" not in st.session_state:
    st.session_state.bp_plan = None
if "bp_plan_error" not in st.session_state:
    st.session_state.bp_plan_error = None
if "bp_parsed_brief" not in st.session_state:
    st.session_state.bp_parsed_brief = None
if "bp_budget" not in st.session_state:
    st.session_state.bp_budget = planner_cfg.default_budget_inr
if "bp_profile" not in st.session_state:
    st.session_state.bp_profile = "Balanced"
if "bp_approved" not in st.session_state:
    st.session_state.bp_approved = False
if "bp_approved_at" not in st.session_state:
    st.session_state.bp_approved_at = None
if "bp_messages" not in st.session_state:
    st.session_state.bp_messages = []
if "bp_usage_logs" not in st.session_state:
    st.session_state.bp_usage_logs = []
if "bp_disagreement_text" not in st.session_state:
    st.session_state.bp_disagreement_text = None
if "bp_solver_override" not in st.session_state:
    st.session_state.bp_solver_override = None
if "bp_pending_budget" not in st.session_state:
    st.session_state.bp_pending_budget = None
if "bp_pending_profile" not in st.session_state:
    st.session_state.bp_pending_profile = None

# Apply deferred updates BEFORE sidebar widgets instantiate.
if st.session_state.bp_pending_budget is not None:
    st.session_state.bp_budget = int(st.session_state.bp_pending_budget)
    st.session_state.bp_pending_budget = None
if st.session_state.bp_pending_profile is not None:
    st.session_state.bp_profile = str(st.session_state.bp_pending_profile)
    st.session_state.bp_pending_profile = None


def _on_controls_change() -> None:
    reset_approval()
    run_plan(planner_cfg)


pages = [
    st.Page(
        "app_pages/planner_page.py",
        title="Planner",
        icon=":material/analytics:",
        default=True,
        help="Enter a campaign brief, inspect view ranges and agent adjustments, review rejections, and approve spend.",
    ),
    st.Page(
        "app_pages/copilot_page.py",
        title="Disagreements & chat",
        icon=":material/forum:",
        help="Inspect the disagreement ledger, chat with the placeholder-guarded copilot, and review token/cost logs.",
    ),
    st.Page(
        "app_pages/health_page.py",
        title="Data & model health",
        icon=":material/monitoring:",
        help="Check real artifact readiness, data note, Day 7 tuning summary, and run non-final reproduction.",
    ),
    st.Page(
        "app_pages/docs_page.py",
        title="Report & demo",
        icon=":material/description:",
        help="Read and download the generated project report, 2-minute demo script, and declarations log.",
    ),
]

page = st.navigation(pages, position="top")

with st.sidebar:
    st.markdown("### BackProof")
    st.caption("EnCode 'Spend It Right' hackathon")

    if st.session_state.bp_approved:
        st.badge("Approved for spend", icon=":material/check_circle:", color="green")
    else:
        st.badge("Pending approval (Rs 0 spent)", icon=":material/schedule:", color="orange")

    st.number_input(
        "Campaign budget (INR)",
        min_value=10_000,
        step=50_000,
        key="bp_budget",
        on_change=_on_controls_change,
    )
    st.select_slider(
        "Risk profile",
        options=list(VALID_PROFILES),
        key="bp_profile",
        on_change=_on_controls_change,
    )

    uploaded = st.file_uploader(
        "Upload candidate pool (JSON)",
        type=["json"],
        help="Upload pre-scored creator candidate objects. No fake creator data is auto-loaded.",
        key="bp_uploader",
    )
    if uploaded is not None:
        try:
            loaded = json.loads(uploaded.getvalue().decode("utf-8"))
            if isinstance(loaded, list):
                st.session_state.bp_candidates = loaded
                reset_approval()
                run_plan(planner_cfg)
                st.success(f"Loaded {len(loaded)} candidates.", title="Pool loaded")
            else:
                st.error("JSON file must contain a list of candidate objects.", title="Invalid JSON")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            st.error(f"Could not parse JSON: {exc}", title="Upload error")

    llm_client = get_llm_client(llm_cfg)
    if llm_client is None:
        st.caption(":orange-badge[Offline copilot] Set `LLM_API_KEY` in `.env` or Secrets for live LLM calls.")
    else:
        st.caption(f":green-badge[LLM connected] `{llm_client.model_name}`")

    st.caption("Past posts suggest, but do not prove, future results.")

st.title(page.title, icon=page.icon)
page.run()
