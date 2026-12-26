"""Disagreements, placeholder-guarded chat, and LLM cost log page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_helpers import get_configs, get_llm_client, reset_approval
from src.copilot import explain_disagreements, handle_chat_message

planner_cfg, copilot_cfg, llm_cfg = get_configs()
llm_client = get_llm_client(llm_cfg)

st.caption("Every explanation uses code-filled placeholders only. Raw digits written by the LLM are rejected.")

plan = st.session_state.bp_plan

# Disagreement ledger section
with st.container(border=True):
    st.subheader("Disagreement ledger", icon=":material/balance:")
    if plan is None:
        st.caption("Load a candidate pool on the Planner page to inspect agent disagreements.")
    else:
        disagreements = plan.get("disagreements") or []
        if disagreements:
            d_df = pd.DataFrame(
                [
                    {
                        "Creator": d["channel_id"],
                        "Decision": d["decision"],
                        "Before": f"{d['allocation_before']['posts']} posts (Rs {d['allocation_before']['spend_inr']:,})",
                        "After": f"{d['allocation_after']['posts']} posts (Rs {d['allocation_after']['spend_inr']:,})",
                        "Trend boost": d["agent_views"]["trend_boost"],
                        "Auditor penalty": d["agent_views"]["auditor_penalty"],
                        "Reason": d["reason"],
                    }
                    for d in disagreements
                ]
            )
            st.dataframe(d_df, hide_index=True, alt="Disagreements between unadjusted and adjusted plans")
            if st.button("Explain disagreements", icon=":material/forum:", key="bp_explain_btn"):
                text, log_entry = explain_disagreements(plan, copilot_cfg, client=llm_client, persist_log=False)
                st.session_state.bp_disagreement_text = text
                st.session_state.bp_usage_logs.append(log_entry)
            if st.session_state.bp_disagreement_text:
                st.info(st.session_state.bp_disagreement_text, title="Placeholder-verified explanation")
        else:
            st.caption("No disagreements between the unadjusted baseline plan and the current plan.")

# Chat interface
st.subheader("Planner chat", icon=":material/chat:")

for msg in st.session_state.bp_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask 'Why not <creator>?' or say 'Cut budget to 6,00,000'", key="bp_chat_input")

suggestions_map = {
    ":material/help: Explain disagreements": "Explain disagreements",
    ":material/trending_down: Cut budget to 6,00,000": "Cut budget to 6,00,000",
    ":material/shield: Switch to Cautious": "Switch profile to Cautious",
}
if plan and plan.get("rejected"):
    first_rej = plan["rejected"][0]["channel_id"]
    suggestions_map[f":material/person_off: Why not {first_rej}?"] = f"Why not {first_rej}?"

if not st.session_state.bp_messages:
    sug_slot = st.empty()
    picked = sug_slot.pills("Try asking:", list(suggestions_map.keys()), label_visibility="collapsed")
    if picked:
        prompt = suggestions_map[picked]
    if prompt:
        sug_slot.empty()

if prompt:
    st.session_state.bp_messages.append({"role": "user", "content": prompt})
    if st.session_state.bp_plan is None:
        reply = "Load a candidate pool first before querying or modifying the plan."
    else:
        res = handle_chat_message(
            prompt,
            candidates=st.session_state.bp_candidates,
            current_plan=st.session_state.bp_plan,
            current_budget_inr=int(st.session_state.bp_budget),
            current_profile=str(st.session_state.bp_profile),
            planner_cfg=planner_cfg,
            copilot_cfg=copilot_cfg,
            client=llm_client,
            solver_fn=st.session_state.bp_solver_override,
            persist_log=False,
        )
        reply = res["reply"]
        st.session_state.bp_usage_logs.append(res["usage_log"])
        if res["plan_changed"]:
            st.session_state.bp_pending_budget = int(res["budget_inr"])
            st.session_state.bp_pending_profile = str(res["profile"])
            st.session_state.bp_plan = res["plan"]
            reset_approval()
    st.session_state.bp_messages.append({"role": "assistant", "content": reply})
    st.rerun()

# Token, cost, and latency log
with st.container(border=True):
    st.subheader("LLM token, cost, and latency log", icon=":material/receipt_long:")
    logs = st.session_state.bp_usage_logs
    if logs:
        total_tokens = sum(int(r.get("total_tokens") or 0) for r in logs)
        mean_lat = sum(float(r.get("latency_ms") or 0.0) for r in logs) / len(logs)
        rejected_count = sum(1 for r in logs if r.get("guard_rejected"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Calls logged", str(len(logs)), border=True)
        c2.metric("Total tokens", f"{total_tokens:,}", border=True)
        c3.metric("Mean latency", f"{mean_lat:.1f} ms", f"{rejected_count} rejected by guard", border=True)
        st.dataframe(pd.DataFrame(logs), hide_index=True, alt="Token, cost, and latency log for copilot calls")
    else:
        st.caption("No copilot calls logged yet.")
