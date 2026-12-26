# BackProof — 2-Minute Demo Script (Brief to Approval)

> **Note:** Read live values directly from the Next.js UI / generated report files during the demo. Do not quote memorized or placeholder numbers.
> **Key reminder:** *"Past posts suggest, but do not prove, future results."*

## 0:00 – 0:20 · Problem & Campaign Brief
- **Screen**: Open `http://localhost:3000` (Planner page) showing the badge *Pending approval (Rs 0 spent)*.
- **Say**: "Brands spend lakhs on creators based on follower counts and vibes. BackProof uses only historical public YouTube Data API v3 data, forbids subscriber counts as a model feature, and spends nothing until a human clicks **Approve plan**."
- **Action**: Paste a plain-English campaign brief (goal, topics, budget `Rs 10,00,000`, avoid topics) and click **Parse brief & build plan**.

## 0:20 – 0:45 · Structured Brief & Optimized Plan with Ranges
- **Screen**: Parsed JSON (`goals`, `topics`, `limits`, `avoid`), KPI cards, Recharts **View estimate ranges** and **Value decomposition** charts, and the creator plan table.
- **Say**: "The language model converts the brief to structured JSON without inventing numbers. FastAPI calls OR-Tools to allocate the budget under hard rules: 4+ creators, max 2 above 1M followers, max 3 posts and 35% budget each. Every row shows **Low views**, **Expected views**, **Trend boost**, **Auditor penalty**, and **Trust**."

## 0:45 – 1:05 · Risk Profile & Disagreement Ledger
- **Screen**: Risk profile toggle (`Cautious` / `Balanced` / `Bold`), then open **Disagreements & chat** (`/copilot`).
- **Action**: Switch profiles and click **Explain disagreements**.
- **Say**: "Shifting risk appetite immediately changes how Auditor penalties and downside risk compete with Trend boosts. Explanations use code-filled placeholders only—any raw digit or spelled-out quantity written by the LLM is rejected."

## 1:05 – 1:30 · Chat Q&A & Live Re-Plan
- **Screen**: **Planner chat** on `/copilot`.
- **Action**: Click `Why not <rejected_creator>?`, then send `Cut budget to 6,00,000`.
- **Say**: "'Why not' pulls the exact rejection reason from the optimizer. Asking to cut the budget re-runs OR-Tools on the server, updates the plan, and resets approval back to pending."

## 1:30 – 1:50 · Rejections, Counterfactuals, Cost Log & Approval
- **Screen**: Return to Planner (`/`), view **Rejected candidates**, **What would change the plan**, **LLM token, cost & latency log** on `/copilot`, then click **Approve plan**.
- **Say**: "Stakeholders inspect rejections, counterfactuals, and exact token/latency logs before approving. Clicking **Approve plan** records the decision; any further edit resets approval."

## 1:50 – 2:00 · Honest Closing
- **Say**: "BackProof is reproducible from config and saved artifacts, enforces the 30-day YouTube API retention rule, keeps all keys strictly server-side, and never treats historical signals as guarantees—**past posts suggest, but do not prove, future results.**"
