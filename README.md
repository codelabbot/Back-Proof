# BackProof — Creator Spending Planner

**EnCode 'Spend It Right' Hackathon** · Python · LightGBM · sentence-transformers · OR-Tools · Streamlit

BackProof converts a plain-English campaign brief and budget (default **Rs 10,00,000**) into a constrained, auditable creator spending plan with:
- Low and expected performance estimates from leak-free history
- Separate visible **Trend boost** and **Auditor penalty** terms
- A **disagreement ledger** explaining changes from the unadjusted baseline
- **Rejected candidates** with plain reasons and **"what would change the plan"** counterfactuals
- An explicit **Approve plan** gate so nothing is spent without human sign-off

> **Important disclaimer:** *Past posts suggest, but do not prove, future results.*

---

## Architecture

```mermaid
flowchart LR
    API["YouTube Data API v3\n(no scraping, 30d retention)"] --> C["src/collect.py"]
    C --> S["src/split.py\nhistory(creator, date) >= 7d lag"]
    S --> B["src/baselines.py\nUsual + 10–90% range"]
    S --> I["src/intel.py\nLightGBM quantiles + PCA + CQR"]
    S --> T["src/trend.py\n50+ frozen topics + LGBMRanker"]
    S --> A["src/auditor.py\nSpike / gap / drift + brief fit"]
    S --> L["src/llm_baseline.py\nAnonymized 200-post baseline"]
    B & I & T & A --> P["src/planner.py\nOR-Tools CP-SAT optimizer"]
    P --> CO["src/copilot.py\nPlaceholder-only LLM guard"]
    P & CO --> UI["app/streamlit_app.py\n4-page Streamlit webapp"]
    UI --> AP["Approve Plan Gate\n(Rs 0 spent until approved)"]
```

---

## Project Structure

```text
Back-Proof/
├── .github/workflows/
│   └── ci.yml                      # Automated non-final CI test suite (Rule 6)
├── .streamlit/
│   ├── config.toml                 # Dual-mode light/dark dashboard theme
│   └── secrets.toml.example        # Empty placeholders for Streamlit Cloud Secrets
├── app/
│   ├── streamlit_app.py            # Main entrypoint (st.navigation top bar + sidebar)
│   ├── ui_helpers.py               # Shared config, st.secrets bridge, optimizer runner
│   └── app_pages/
│       ├── planner_page.py         # Brief input, KPIs, Altair charts, plan table, Approve gate
│       ├── copilot_page.py         # Disagreement ledger, placeholder-guarded chat, cost log
│       ├── health_page.py          # Artifact readiness, Day 7 summary, Data note, reproduce button
│       └── docs_page.py            # Report, 2-minute demo script, declarations viewer
├── data/
│   ├── .gitkeep
│   └── seed_channels.csv.example   # Required header format (channel_id,price_band)
├── models/
│   └── .gitkeep                    # Saved model bundles directory (used by reproduce.py)
├── reports/
│   ├── data_note.md                # Code-generated data note (sources, terms, gaps, splits)
│   ├── day7_summary.md             # Code-generated one-page tuning comparison
│   ├── demo_script.md              # Timed 2-minute demo script (brief to approval)
│   ├── final_report.md             # Code-generated <=6-page report (real files only)
│   ├── reproduce_status.json       # Non-final reproducibility status
│   └── saved_predictions_manifest.json  # Honest inventory of prediction/result artifacts
├── scripts/
│   └── download_data.py            # Official YouTube Data API v3 downloader wrapper
├── src/
│   ├── __init__.py
│   ├── collect.py                  # Official YouTube API v3 collector (cache, resume, 30d purge)
│   ├── split.py                    # Temporal splits, 10% unseen holdout, leak-free history()
│   ├── data_note.py                # Generates reports/data_note.md from artifacts
│   ├── baselines.py                # Target z, usual & quantile baselines, creator bootstrap
│   ├── intel.py                    # LightGBM quantile models, train-only PCA, conformal cal
│   ├── llm_baseline.py             # Anonymized LLM baseline (tuning default; final switch)
│   ├── day7_summary.py             # Generates reports/day7_summary.md from result JSONs
│   ├── trend.py                    # Frozen 50+ topics, smoothed growth, LightGBM ranker
│   ├── auditor.py                  # Spike/gap/drift trust score, brief fit, 20-draw eval
│   ├── planner.py                  # OR-Tools CP-SAT optimizer, publish probability, profiles
│   ├── backtest.py                 # 5-week tuning-only backtest, ablations, 20% Auditor test
│   ├── copilot.py                  # Brief->JSON, placeholder-only LLM guard, usage/cost logger
│   ├── reproduce.py                # Non-final reproduction runner (`make reproduce`)
│   └── report_builder.py           # Generates reports/final_report.md and manifest
├── tests/                          # Unit, leakage, injection, and multi-page AppTest suite
├── AGENTS.md                       # Mandatory project rules (1–7)
├── DECLARATIONS.md                 # Log of models, libraries, datasets, and AI tools
├── Makefile                        # install, test, reproduce, app, clean, guarded test-final
├── config.yaml                     # Centralized random seed, dates, pricing, thresholds
├── packages.txt                    # System dependency (libgomp1 for LightGBM on Linux)
├── pyproject.toml                  # Package metadata, pytest markers, tool config
└── requirements.txt                # Python dependencies
```

---

## Setup & Usage

### 1. Create a virtual environment and install dependencies
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Configure secrets (`.env`)
Copy `.env.example` to `.env` (never commit `.env`):
```powershell
Copy-Item .env.example .env
```
Keys used: `YOUTUBE_API_KEY`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_API_BASE_URL`.

### 3. Add seed channels & download data
Copy `data/seed_channels.csv.example` to `data/seed_channels.csv`, populate your channel IDs and price bands, then run:
```powershell
python scripts/download_data.py
```
- Official YouTube Data API v3 only (no scraping).
- Cached under `data/raw/` (git-ignored) with automatic 30-day expiry/refresh (`--purge-expired`).

### 4. Run the non-final pipeline
```powershell
python -m src.split
python -m src.data_note
python -m src.baselines
python -m src.intel
python -m src.llm_baseline
python -m src.trend
python -m src.auditor
python -m src.day7_summary
python -m src.reproduce
python -m src.report_builder
```
> **Rule 6 — Final test protection:** Never run `pytest -m final`, `make test-final CONFIRM_FINAL=1`, or `python -m src.llm_baseline --split final_test --confirm-final` unless you explicitly intend to run the single frozen final evaluation.

### 5. Run tests & launch the webapp
```powershell
python -m unittest discover -s tests -v
# or with pytest installed (defaults to -m 'not final'):
python -m pytest

streamlit run app/streamlit_app.py
```

---

## Deploying to Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**.
2. Select repository **`codelabbot/Back-Proof`**, branch **`main`**, main file path **`app/streamlit_app.py`**.
3. Paste your keys from `.streamlit/secrets.toml.example` into **App settings → Secrets**.
4. Click **Deploy**. `requirements.txt` and `packages.txt` (`libgomp1`) are picked up automatically.

---

## Current Workspace Status
No live dataset (`data/seed_channels.csv`, `data/raw/youtube_videos.csv`), `.env`, or saved model bundles exist yet in this workspace, so report tables generated by `src.report_builder` and `src.day7_summary` currently show `Pending` with zero fabricated numbers. See [reports/final_report.md](reports/final_report.md) and [reports/saved_predictions_manifest.json](reports/saved_predictions_manifest.json).
