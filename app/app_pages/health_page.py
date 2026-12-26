"""Data and model readiness dashboard driven strictly by real report files."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_helpers import ROOT, read_json_optional, read_text_optional
from src.reproduce import reproduce_results

st.caption("Shows real local artifacts only. Nothing is invented or simulated.")

manifest = read_json_optional("reports/saved_predictions_manifest.json")
repro_status = read_json_optional("reports/reproduce_status.json")

col_a, col_b = st.columns([2, 1], vertical_alignment="bottom")
with col_a:
    if repro_status:
        st.caption(
            f"Last reproduce run: `{repro_status.get('generated_at_utc')}` · "
            f"Final test executed: `{repro_status.get('final_test_executed')}`"
        )
with col_b:
    if st.button("Rebuild non-final reports", icon=":material/refresh:", width="stretch", key="bp_repro_btn"):
        res = reproduce_results(config_path=ROOT / "config.yaml", env_path=ROOT / ".env")
        st.toast("Rebuilt non-final reports (final test protected).", icon=":material/check_circle:")
        st.rerun()

# Artifact checklist table
with st.container(border=True):
    st.subheader("Artifact readiness", icon=":material/inventory_2:")
    if manifest and manifest.get("artifacts"):
        rows = [
            {
                "Artifact": key,
                "Path": info["path"],
                "Present": info["present"],
                "Size (bytes)": info["size_bytes"],
            }
            for key, info in manifest["artifacts"].items()
        ]
        df = pd.DataFrame(rows)
        present_n = int(df["Present"].sum())
        st.metric("Artifacts present", f"{present_n} / {len(df)}", border=True)
        st.dataframe(
            df,
            hide_index=True,
            alt="Presence and file size of BackProof result artifacts",
            column_config={"Present": st.column_config.CheckboxColumn()},
        )
    else:
        st.info("Manifest not generated yet. Run `python -m src.report_builder`.", title="No manifest found")

tab_d7, tab_dn = st.tabs(["Day 7 summary", "Data note"])
with tab_d7:
    text = read_text_optional("reports/day7_summary.md")
    st.markdown(text if text else "_`reports/day7_summary.md` not found._")
with tab_dn:
    text = read_text_optional("reports/data_note.md")
    st.markdown(text if text else "_`reports/data_note.md` not found._")
