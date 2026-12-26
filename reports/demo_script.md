# BackProof — 2-Minute Demo Script (Brief to Approval)

> **Note:** Read live values directly from the Streamlit UI / generated report files during the demo. Do not quote memorized or placeholder numbers.
> **Key reminder:** *"Past posts suggest, but do not prove, future results."*

## 0:00 – 0:20 · Problem & Campaign Brief
- **Screen**: Open `app/streamlit_app.py` showing the empty approval alert (*"Pending approval — Rs 0 spent until you approve"*).
- **Say**: "Brands spend lakhs on creators based on follower counts and vibes. BackProof uses only historical public YouTube Data API v3 data, forbids subscriber counts as a model feature, and spends nothing until a human clicks **Approve**."
- **Action**: Paste a plain-English campaign brief (goal, topics, budget `Rs 10,00,000`, avoid topics) and click **Parse brief and build plan**.

## 0:20 – 0:45 · Structured Brief & Optimized Plan with Ranges
- **Screen**: Parsed JSON (`goals`, `topics`, `limits`, `avoid`), KPI cards, and the creator spending plan table.
- **Say**: "The language model converts the brief to structured JSON without inventing numbers. OR-Tools then allocates the budget under hard rules: 4+ creators, max 2 above 1M followers, max 3 posts and 35% budget each. Every row shows **Low views**, **Expected views**, and separate **Base value**, **Risk penalty**, **Trend boost**, and **Auditor penalty** columns."

## 0:45 – 1:05 · Risk Slider & Disagreement Ledger
- **Screen**: Sidebar **Risk profile** slider and **Disagreement ledger**.
- **Action**: Move the slider from **Balanced** → **Cautious** → **Bold**, then click **Explain disagreements**.
- **Say**: "Shifting risk appetite immediately changes how strongly Auditor penalties and downside risk compete with Trend boosts. Every difference from the unadjusted baseline is logged in the disagreement ledger. Explanations use code-filled placeholders only—any raw digit written by the LLM is rejected."

## 1:05 – 1:30 · Chat Q&A & Live Re-Plan
- **Screen**: **Planner chat** at the bottom.
- **Action**: Ask `Why not <rejected_creator_id>?`, then send `Cut budget to 6,00,000`.
- **Say**: "'Why not' pulls the exact rejection reason from the optimizer—no hallucinated scores. Asking to cut the budget re-runs OR-Tools in code, updates the plan, and resets approval back to pending."

## 1:30 – 1:50 · Rejections, Counterfactuals, Cost Log & Approval
- **Screen**: **Rejected candidates**, **What would change the plan**, **LLM token, cost, and latency log** expander, and **Approve plan** button.
- **Action**: Briefly open the token/cost log, then click **Approve plan**.
- **Say**: "Before signing off, stakeholders see who was rejected, what budget or profile change would flip the plan, and the exact token/latency cost of every copilot call. Clicking **Approve plan** writes an auditable approval record; any further edit resets approval."

## 1:50 – 2:00 · Honest Closing
- **Say**: "BackProof is fully reproducible from config and saved artifacts, keeps raw YouTube data within the 30-day retention rule, and never treats historical signals as guarantees—**past posts suggest, but do not prove, future results.**"
