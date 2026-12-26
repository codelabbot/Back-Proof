"""Report, 2-minute demo script, and declarations viewer page."""

from __future__ import annotations

import streamlit as st

from app.ui_helpers import read_text_optional

st.caption("Downloadable submission documents generated from repository files.")

tab_rep, tab_demo, tab_decl = st.tabs(["Final report", "2-minute demo script", "Declarations"])

with tab_rep:
    rep_md = read_text_optional("reports/final_report.md")
    if rep_md:
        st.download_button(
            "Download final_report.md",
            data=rep_md,
            file_name="final_report.md",
            mime="text/markdown",
            icon=":material/download:",
        )
        st.markdown(rep_md)
    else:
        st.info("`reports/final_report.md` not found. Run `python -m src.report_builder`.")

with tab_demo:
    demo_md = read_text_optional("reports/demo_script.md")
    if demo_md:
        st.download_button(
            "Download demo_script.md",
            data=demo_md,
            file_name="demo_script.md",
            mime="text/markdown",
            icon=":material/download:",
        )
        st.markdown(demo_md)
    else:
        st.info("`reports/demo_script.md` not found.")

with tab_decl:
    decl_md = read_text_optional("DECLARATIONS.md")
    if decl_md:
        st.markdown(decl_md)
    else:
        st.info("`DECLARATIONS.md` not found.")
