# BackProof — Creator Spending Planner

**EnCode 'Spend It Right' Hackathon** · Python ML (`pandas`, `LightGBM`, `sentence-transformers`, `OR-Tools`, `pytest`) · **FastAPI** · **Next.js** (TypeScript, Tailwind CSS, shadcn/ui, Recharts) · **No Streamlit**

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
    P & CO --> FA["api/main.py\nFastAPI REST API"]
    FA --> WEB["web/\nNext.js + TypeScript + Tailwind + shadcn/ui + Recharts"]
    WEB --> AP["Approve Plan Gate\n(Rs 0 spent until approved)"]
```

---

## Project Structure

```text
Back-Proof/
├── .github/workflows/ci.yml        # Automated non-final CI test suite (Rule 6)
├── api/
│   ├── __init__.py
│   ├── main.py                     # FastAPI routes + CORS
│   ├── schemas.py                  # Pydantic request models
│   └── service.py                  # Testable service layer (server-side secrets only)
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
│   └── saved_predictions_manifest.json
├── scripts/
│   └── download_data.py            # Official YouTube Data API v3 downloader wrapper
├── src/
│   ├── collect.py                  # Official YouTube API v3 collector (cache, resume, 30d purge)
│   ├── split.py                    # Temporal splits, 10% unseen holdout, leak-free history()
│   ├── data_note.py                # Generates reports/data_note.md
│   ├── baselines.py                # Target z, usual & quantile baselines, creator bootstrap
│   ├── intel.py                    # LightGBM quantile models, train-only PCA, conformal cal
│   ├── llm_baseline.py             # Anonymized LLM baseline (tuning default; final switch)
│   ├── day7_summary.py             # Generates reports/day7_summary.md
│   ├── trend.py                    # Frozen 50+ topics, smoothed growth, LightGBM ranker
│   ├── auditor.py                  # Spike/gap/drift trust score, brief fit, 20-draw eval
│   ├── planner.py                  # OR-Tools CP-SAT optimizer, publish probability, profiles
│   ├── backtest.py                 # 5-week tuning-only backtest, ablations, 20% Auditor test
│   ├── copilot.py                  # Brief->JSON, placeholder/word-number guard, usage logger
│   ├── reproduce.py                # Non-final reproduction runner (`make reproduce`)
│   └── report_builder.py           # Generates reports/final_report.md and manifest
├── tests/                          # Unit, leakage, injection, and API service tests
├── web/                            # Next.js 15 + TypeScript + Tailwind + shadcn/ui + Recharts
│   ├── .env.example                # NEXT_PUBLIC_API_URL only (never secrets!)
│   ├── package.json
│   └── src/
│       ├── app/                    # Planner (/), Copilot (/copilot), Health (/health), Docs (/docs)
│       ├── components/             # AppNav, PlannerProvider, shadcn/ui Button/Card/Badge
│       ├── lib/                    # Typed FastAPI client & INR formatters
│       └── types/                  # Shared TypeScript interfaces
├── AGENTS.md                       # Mandatory project rules (1–7, no Streamlit)
├── DECLARATIONS.md                 # Log of models, libraries, datasets, and AI tools
├── Makefile                        # install, install-web, test, reproduce, api, web, clean
├── config.yaml                     # Centralized random seed, dates, pricing, thresholds
├── pyproject.toml                  # Package metadata, pytest markers, tool config
└── requirements.txt                # Python ML + FastAPI dependencies
```

---

## Setup & Usage

### 1. Python ML & FastAPI backend
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```
Populate server-side `.env` (never commit `.env`, never put keys in `web/`):
- `YOUTUBE_API_KEY`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_API_BASE_URL`

Start the API:
```powershell
uvicorn api.main:app --reload --port 8000
```
Interactive OpenAPI docs: `http://localhost:8000/docs`.

### 2. Next.js web frontend
```powershell
Copy-Item web\.env.example web\.env.local
npm --prefix web install
npm --prefix web run dev
```
Open `http://localhost:3000`.

### 3. Data collection & non-final pipeline
Copy `data/seed_channels.csv.example` to `data/seed_channels.csv`, populate your channel IDs and price bands, then run:
```powershell
python scripts/download_data.py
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

### 4. Tests
```powershell
python -m unittest discover -s tests -v
# or once pytest is installed (defaults to -m 'not final'):
python -m pytest
```

---

## Current Workspace Status
No live dataset (`data/seed_channels.csv`, `data/raw/youtube_videos.csv`), `.env`, or saved model bundles exist yet in this workspace, so report tables generated by `src.report_builder` and `src.day7_summary` currently show `Pending` with zero fabricated numbers.
