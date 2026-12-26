"""Planner page: brief input, KPIs, Altair charts, plan table, rejections, and approval."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

from app.ui_helpers import get_configs, get_llm_client, reset_approval, run_plan
from src.copilot import parse_brief_to_json

planner_cfg, copilot_cfg, llm_cfg = get_configs()
llm_client = get_llm_client(llm_cfg)

st.caption("All calculations are made by the OR-Tools planner. Nothing is spent until you click Approve.")

# Campaign brief card
with st.container(border=True):
    st.subheader("Campaign brief", icon=":material/edit_note:")
    brief_text = st.text_area(
        "Plain-English brief",
        placeholder="Example: Promote our developer laptop launch to Indian tech creators. Budget Rs 10,00,000. Focus on coding and benchmarks. Avoid gambling or crypto.",
        key="bp_brief_input",
    )
    col_btn, col_status = st.columns([1, 2], vertical_alignment="bottom")
    with col_btn:
        if st.button(
            "Parse brief and build plan",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            key="bp_build_btn",
        ):
            parsed, log_entry = parse_brief_to_json(brief_text, copilot_cfg, client=llm_client, persist_log=False)
            st.session_state.bp_parsed_brief = parsed
            st.session_state.bp_usage_logs.append(log_entry)
            if "budget_inr" in parsed.get("limits", {}):
                st.session_state.bp_pending_budget = int(parsed["limits"]["budget_inr"])
            reset_approval()
            run_plan(planner_cfg)
            if st.session_state.bp_pending_budget is not None:
                st.rerun()
    with col_status:
        if st.session_state.bp_approved:
            st.success(f"Plan approved at {st.session_state.bp_approved_at}.", title="Approved for spend")
        else:
            st.warning("Pending approval — Rs 0 spent until you approve.", title="Not yet approved")

    if st.session_state.bp_parsed_brief is not None:
        with st.expander("Parsed brief JSON", icon=":material/data_object:", expanded=True):
            st.json(st.session_state.bp_parsed_brief)

if st.session_state.bp_plan_error:
    st.error(st.session_state.bp_plan_error, title="OR-Tools not installed")

if not st.session_state.bp_candidates:
    st.warning(
        "No candidate creator pool is loaded. Collect data via `python scripts/download_data.py` "
        "(requires `data/seed_channels.csv` and `YOUTUBE_API_KEY` in `.env`) or upload a candidate JSON file in the sidebar.",
        title="No candidate data available",
    )
elif st.session_state.bp_plan is None and not st.session_state.bp_plan_error:
    run_plan(planner_cfg)

plan = st.session_state.bp_plan
if plan is not None:
    if plan["status"] == "infeasible":
        st.error(plan.get("reason", "No feasible plan found."), title="Plan infeasible")
    else:
        totals = plan["totals"]

        # KPI cards row
        with st.grid(4, gap="medium"):
            st.metric(
                "Total spend",
                f"Rs {plan['total_spend_inr']:,}",
                f"Remaining Rs {plan['remaining_budget_inr']:,}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Creators selected",
                str(plan["n_selected_creators"]),
                f"{plan['n_selected_1m_plus']} with 1M+",
                border=True,
                height="stretch",
            )
            st.metric(
                "Expected views (low–exp)",
                f"{totals['low_views_weighted']:,.0f} – {totals['expected_views_weighted']:,.0f}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Net objective value",
                f"{totals['net_value']:,.1f}",
                f"Trend +{totals['trend_boost']:,.0f} / Audit -{totals['auditor_penalty']:,.0f}",
                border=True,
                height="stretch",
            )

        sel_df = pd.DataFrame(
            [
                {
                    "Creator": r["channel_id"],
                    "Posts": r["posts"],
                    "Band": r["follower_band"],
                    "Spend (INR)": r["spend_inr"],
                    "Low views": r["low_views_weighted"],
                    "Expected views": r["expected_views_weighted"],
                    "Base value": r["base_value"],
                    "Risk penalty": r["risk_penalty"],
                    "Trend boost": r["trend_boost"],
                    "Auditor penalty": r["auditor_penalty"],
                    "Net value": r["net_value"],
                    "Trust score": r["trust_score"],
                }
                for r in plan["selected"]
            ]
        )

        # Charts row (Altair — single chart engine for this analytical page)
        ch_col1, ch_col2 = st.columns(2)
        with ch_col1:
            with st.container(border=True):
                st.subheader("View estimate ranges", icon=":material/show_chart:")
                range_chart = (
                    alt.Chart(sel_df)
                    .mark_rule(strokeWidth=4)
                    .encode(
                        x=alt.X("Creator:N", sort="-y"),
                        y=alt.Y("Low views:Q", title="Weighted views"),
                        y2="Expected views:Q",
                        tooltip=["Creator", "Posts", "Low views", "Expected views", "Spend (INR)"],
                    )
                    + alt.Chart(sel_df)
                    .mark_circle(size=90)
                    .encode(
                        x=alt.X("Creator:N", sort="-y"),
                        y="Expected views:Q",
                        tooltip=["Creator", "Expected views"],
                    )
                )
                st.altair_chart(
                    range_chart.properties(height=280),
                    alt="Range of low to expected weighted views per selected creator",
                )

        with ch_col2:
            with st.container(border=True):
                st.subheader("Value decomposition", icon=":material/stacked_bar_chart:")
                decomp_rows = []
                for r in plan["selected"]:
                    decomp_rows.append({"Creator": r["channel_id"], "Term": "Base value", "Value": r["base_value"]})
                    decomp_rows.append({"Creator": r["channel_id"], "Term": "Trend boost", "Value": r["trend_boost"]})
                    decomp_rows.append({"Creator": r["channel_id"], "Term": "Risk penalty", "Value": -r["risk_penalty"]})
                    decomp_rows.append({"Creator": r["channel_id"], "Term": "Auditor penalty", "Value": -r["auditor_penalty"]})
                decomp_df = pd.DataFrame(decomp_rows)
                bar_chart = (
                    alt.Chart(decomp_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("Creator:N"),
                        y=alt.Y("Value:Q", title="Contribution to net value"),
                        color=alt.Color("Term:N"),
                        tooltip=["Creator", "Term", "Value"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(
                    bar_chart,
                    alt="Breakdown of base value, trend boost, risk penalty, and auditor penalty per creator",
                )

        # Plan table & approve bar
        with st.container(border=True):
            st.subheader("Creator spending plan", icon=":material/table_chart:")
            st.dataframe(
                sel_df,
                hide_index=True,
                alt="Selected creator spending plan with view ranges and agent adjustments",
                column_config={
                    "Spend (INR)": st.column_config.NumberColumn(format="Rs %d"),
                    "Low views": st.column_config.NumberColumn(format="%.0f"),
                    "Expected views": st.column_config.NumberColumn(format="%.0f"),
                    "Base value": st.column_config.NumberColumn(format="%.1f"),
                    "Risk penalty": st.column_config.NumberColumn(format="%.1f"),
                    "Trend boost": st.column_config.NumberColumn(format="%.1f"),
                    "Auditor penalty": st.column_config.NumberColumn(format="%.1f"),
                    "Net value": st.column_config.NumberColumn(format="%.1f"),
                    "Trust score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                },
            )
            a_col1, a_col2, a_col3 = st.columns([1, 1, 2], vertical_alignment="center")
            with a_col1:
                if st.button(
                    "Approve plan",
                    icon=":material/check_circle:",
                    type="primary",
                    disabled=bool(st.session_state.bp_approved),
                    width="stretch",
                    key="bp_approve_btn",
                ):
                    now_iso = datetime.now(timezone.utc).isoformat()
                    st.session_state.bp_approved = True
                    st.session_state.bp_approved_at = now_iso
                    approval_record = {
                        "approved_at_utc": now_iso,
                        "profile": plan["profile"],
                        "budget_inr": plan["budget_inr"],
                        "total_spend_inr": plan["total_spend_inr"],
                        "selected": [
                            {"channel_id": r["channel_id"], "posts": r["posts"], "spend_inr": r["spend_inr"]}
                            for r in plan["selected"]
                        ],
                    }
                    copilot_cfg.approvals_log_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    with copilot_cfg.approvals_log_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(approval_record) + "\n")
                    st.rerun()
            with a_col2:
                st.download_button(
                    "Download plan JSON",
                    data=json.dumps(plan, indent=2),
                    file_name="backproof_plan.json",
                    mime="application/json",
                    icon=":material/download:",
                    width="stretch",
                )
            with a_col3:
                st.caption("Any change to budget, brief, risk profile, or chat resets approval immediately.")

        # Rejected candidates & counterfactuals
        tab_rej, tab_sens = st.tabs(["Rejected candidates", "What would change the plan"])
        with tab_rej:
            rej = plan.get("rejected") or []
            if rej:
                rej_df = pd.DataFrame(
                    [
                        {
                            "Creator": r["channel_id"],
                            "Stage": r["stage"],
                            "Price (INR)": r.get("price_per_post_inr"),
                            "Prior 28d posts": r.get("posts_prev_28d"),
                            "Trust": r.get("trust_score"),
                            "Reasons": "; ".join(r.get("reasons") or []),
                        }
                        for r in rej
                    ]
                )
                st.dataframe(rej_df, hide_index=True, alt="Rejected creator candidates with reasons")
            else:
                st.caption("No rejected candidates.")
        with tab_sens:
            sens = plan.get("what_would_change_plan") or []
            if sens:
                sens_df = pd.DataFrame(
                    [
                        {
                            "Scenario": s["scenario"],
                            "Status": s["status"],
                            "Changes": "; ".join(s["changes"]) if s["changes"] else "No change",
                        }
                        for s in sens
                    ]
                )
                st.dataframe(sens_df, hide_index=True, alt="Counterfactual scenarios that change the creator plan")
