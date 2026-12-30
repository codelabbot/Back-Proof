<div align="center">

# BackProof

**Evidence-backed, leak-free creator spending planner for the EnCode 'Spend It Right' hackathon.**

[![CI](https://github.com/codelabbot/Back-Proof/actions/workflows/ci.yml/badge.svg)](https://github.com/codelabbot/Back-Proof/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-15.5-000000?logo=next.js&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-brightgreen)
![OR-Tools](https://img.shields.io/badge/OR--Tools-9.15-4285F4)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

</div>

BackProof converts a plain-English campaign brief and budget (default **Rs 10,00,000**) into a constrained, auditable creator spending plan with:

- **Low and expected outcome estimates** from strictly leak-free historical posts
- **Separate visible Trend boost and Auditor penalty terms** on every allocation
- **Disagreement ledger** explaining how the optimized plan diverges from the unadjusted baseline
- **Rejected candidates with plain reasons** and **"what would change the plan"** counterfactuals
- **Explicit human Approve gate** so nothing is spent without sign-off
- **Account auth & persistent workspace** backed by SQLite with `scrypt` password hashing and dark/light UI theming

> **Disclaimer:** *Past posts suggest, but do not prove, future results.*

---

## Key Design Guarantees

| Guarantee | Enforcement |
| --- | --- |
| **Strict temporal cutoff** | All dates live in `config.yaml`. Every feature calls `src/split.py:history(creator, prediction_date)` with a **≥ 7-day lag** before `prediction_date`. |
| **No fabrication** | Reports and API responses compute numbers only from real files; missing artifacts surface as `Pending` instead of placeholder metrics. |
| **No follower bias in ML** | Channel subscriber count is **never** passed as a model feature in `src/intel.py` (used only for pricing bands and the most-followed baseline). |
| **Guarded LLM copilot** | `src/copilot.py` forces placeholders filled by Python code and rejects both numeric digits **and** spelled-out quantities outside allowed slots. |
| **Human spend gate** | Plans default to draft; `POST /plan/approve` logs explicit approval before any spend is committed. |
| **30-day API retention & secrets** | Official YouTube Data API v3 only (no scraping); raw data stays in git-ignored `data/raw/`; secrets live exclusively in server-side `.env`. |
| **Protected final test** | Default pytest runs exclude `@pytest.mark.final` (`pytest -m "not final"`); final evaluation requires explicit confirmation. |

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
    P & CO --> FA["api/main.py\nFastAPI + SQLite Auth"]
    FA --> WEB["web/\nNext.js 15 + Tailwind + Recharts"]
    WEB --> AP["Approve Plan Gate\n(Rs 0 spent until approved)"]
```

---

## API Endpoint Reference

All routes are served by `api/main.py` (interactive OpenAPI schema at `http://localhost:8000/docs`).

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Liveness check and installed ML/API dependency flags |
| `GET` | `/config` | Public | Public subset of `config.yaml` (dates, seed, price bands, risk profiles) |
| `GET` | `/artifacts` | Public | Presence status of collected data, models, and generated reports |
| `GET` | `/reports/{name}` | Public | Reads code-generated reports (`data_note`, `day7_summary`, `final_report`, etc.) |
| `GET` | `/usage` | Public | Returns LLM copilot token/cost/latency usage logs |
| `POST` | `/reproduce` | Public | Runs the non-final reproducibility pipeline (`src/reproduce.py`) |
| `POST` | `/brief/parse` | Public | Converts plain-English brief to structured JSON via guarded copilot |
| `POST` | `/plan` | Public | Runs OR-Tools CP-SAT optimizer with visible Trend/Auditor terms |
| `POST` | `/plan/disagreements/explain` | Public | Explains ledger disagreements using placeholder-filled prose |
| `POST` | `/plan/approve` | Optional Bearer | Records explicit human approval in `reports/approved_plans.jsonl` (attributes user if signed in) |
| `POST` | `/chat` | Public | Answers "Why not this creator?" or applies constraints and re-runs planner |
| `POST` | `/auth/register` | Public | Creates a user account (`scrypt` salted hash) and issues session token |
| `POST` | `/auth/login` | Public | Authenticates credentials and issues session token |
| `POST` | `/auth/logout` | Optional Bearer | Revokes the active bearer token |
| `GET` | `/auth/me` | **Bearer token** | Returns the currently authenticated user profile |
| `GET` | `/workspace/plans` | **Bearer token** | Lists saved campaign plans owned by the signed-in user |
| `POST` | `/workspace/plans` | **Bearer token** | Saves a draft or approved plan to SQLite |
| `GET` | `/workspace/plans/{plan_id}` | **Bearer token** | Retrieves one saved plan belonging to the signed-in user |
| `DELETE` | `/workspace/plans/{plan_id}` | **Bearer token** | Deletes a saved plan belonging to the signed-in user |

---

## Web App Pages

Served from `web/` (Next.js 15 App Router, TypeScript, Tailwind CSS with dark/light class theme, shadcn/ui pattern, Recharts):

| Route | Purpose |
| --- | --- |
| `/` | Campaign brief input, risk profile selector (`Cautious`, `Balanced`, `Bold`), OR-Tools plan table & Recharts range visualization, disagreement ledger, rejected candidates, Save & Approve controls |
| `/copilot` | Placeholder-guarded chat assistant for counterfactuals and budget edits |
| `/saved` | Authenticated user's persisted campaign plans (load, inspect, or delete) |
| `/login` | Sign-in and account registration connected to `/auth/*` |
| `/health` | Live FastAPI connectivity, dependency flags, artifact checklist, and usage log viewer |
| `/docs` | Embedded viewer for code-generated project reports and methodology |

---

## Project Structure

```text
Back-Proof/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   └── bug_report.md           # Structured bug report template
│   ├── PULL_REQUEST_TEMPLATE.md    # BackProof Rules 1–7 PR checklist
│   └── workflows/ci.yml            # Full ML install, non-final pytest, web typecheck & build
├── api/
│   ├── __init__.py
│   ├── main.py                     # FastAPI routes, CORS, Bearer auth
│   ├── schemas.py                  # Pydantic request/response models
│   ├── service.py                  # Testable service layer (server-side secrets only)
│   └── store.py                    # SQLite user auth (scrypt) & saved-plan workspace store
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
├── tests/                          # 16 test modules covering src/, api/, auth, leakage, guards
├── web/                            # Next.js 15 + TypeScript + Tailwind + shadcn/ui + Recharts
│   ├── .env.example                # NEXT_PUBLIC_API_URL only (never secrets)
│   ├── package.json
│   ├── package-lock.json
│   └── src/
│       ├── app/                    # /, /copilot, /saved, /login, /health, /docs
│       ├── components/             # AppNav, AuthProvider, PlannerProvider, ThemeProvider, ui/
│       ├── lib/                    # Typed FastAPI client & INR formatters
│       └── types/                  # Shared TypeScript interfaces
├── .editorconfig                   # Consistent indentation & line endings
├── .env.example                    # Server-side env variable names (no values)
├── AGENTS.md                       # Mandatory project rules (1–7)
├── CONTRIBUTING.md                 # Contribution workflow & verification commands
├── DECLARATIONS.md                 # Log of models, libraries, datasets, and AI tools
├── LICENSE                         # MIT License
├── Makefile                        # install, install-web, test, reproduce, api, web, clean
├── SECURITY.md                     # Security policy, auth design, 30-day retention
├── config.yaml                     # Centralized random seed, dates, pricing, thresholds
├── pyproject.toml                  # Package metadata, license, pytest markers
└── requirements.txt                # Exact pinned Python ML + FastAPI dependencies
```

---

## Quickstart

### 1. Python ML & FastAPI backend

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Populate server-side `.env` (never commit `.env`, never place keys in `web/`):

```dotenv
YOUTUBE_API_KEY=your_youtube_data_api_v3_key
LLM_API_KEY=your_llm_provider_key
LLM_MODEL=your_model_name
LLM_API_BASE_URL=https://api.example.com/v1
```

Start the API:

```powershell
uvicorn api.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

### 2. Next.js web frontend

```powershell
Copy-Item web\.env.example web\.env.local
npm --prefix web ci
npm --prefix web run dev
```

Open `http://localhost:3000`.

### 3. Data collection & non-final ML pipeline

Copy `data/seed_channels.csv.example` to `data/seed_channels.csv`, populate real channel IDs and price bands, then run:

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

> **Rule 6 — Final test protection:** Never run `pytest -m final`, `make test-final CONFIRM_FINAL=1`, or `python -m src.llm_baseline --split final_test --confirm-final` unless you explicitly intend to execute the single frozen final evaluation.

### 4. Verification

```powershell
# Python non-final test suite (pytest defaults to -m "not final")
.venv\Scripts\pytest.exe -m "not final" -v

# Frontend typecheck & production build
npm --prefix web run typecheck
npm --prefix web run build
```

---

## Current Status

- **Completed:** Full Python ML & OR-Tools pipeline modules, FastAPI backend with SQLite auth & saved plans, Next.js 15 dark/light frontend, exact pinned `requirements.txt` and `web/package-lock.json`, CI workflow, MIT license, security/contributing guides, and PR/issue templates.
- **Pending real inputs:** No live dataset (`data/seed_channels.csv`, `data/raw/youtube_videos.csv`), server-side `.env`, or trained model bundles exist yet in this workspace. Consequently, report tables generated by `src.report_builder` and `src.day7_summary` honestly display `Pending` with zero fabricated metrics.

---

## Contributing, Security & License

- **Contributing:** See [CONTRIBUTING.md](./CONTRIBUTING.md) and follow the Rules 1–7 checklist in [.github/PULL_REQUEST_TEMPLATE.md](./.github/PULL_REQUEST_TEMPLATE.md).
- **Security:** See [SECURITY.md](./SECURITY.md) for secret management, `scrypt` auth details, spend-gate controls, and 30-day YouTube API data retention.
- **Declarations:** All models, libraries, datasets, and AI tools are logged in [DECLARATIONS.md](./DECLARATIONS.md).
- **License:** Released under the [MIT License](./LICENSE).
