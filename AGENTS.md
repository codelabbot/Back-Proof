---
description: Core project rules, architecture, and workflow constraints for BackProof (EnCode 'Spend It Right' hackathon).
---

# BackProof — Project Rules

## Overview
- **Project**: BackProof (EnCode 'Spend It Right' hackathon)
- **Input**: Campaign brief + budget (default **Rs 10,00,000** / `1,000,000` INR).
- **Output**: Creator spending plan containing:
  - Low / high performance or outcome estimates
  - Supporting evidence for selected creators
  - Rejected candidates with reasons
  - What would change the plan (sensitivity / decision-flip conditions)

## Stack
- **ML (Python)**: `pandas`, `LightGBM`, `sentence-transformers`, `OR-Tools`, `pytest` (with `numpy`, `scikit-learn`, `PyYAML`, `python-dotenv`, `requests`)
- **API**: **FastAPI** (`api/`, served with `uvicorn`)
- **Web app**: **Next.js**, **TypeScript**, **Tailwind CSS**, **shadcn/ui**, and **Recharts** (`web/`)
- **No Streamlit** — do not add, import, or use Streamlit anywhere in this project.

## Mandatory Rules
1. **Strict Temporal Cutoff**: Never use information dated after the `prediction_date` configured in `config.yaml` (no data leakage in features, embeddings, historical stats, labels, or evidence).
2. **No Fabrication**: Never invent data, metrics, benchmarks, citations, dates, or results. If something fails, is missing, or cannot be verified, state it explicitly.
3. **Centralized Config & Determinism**: Use a fixed random seed and store **all** dates (including `prediction_date` and split boundaries) in `config.yaml`. Do not hardcode seeds or dates inside source modules.
4. **Server-Side Secrets Only**: Store API keys and secrets only in server-side `.env` (never committed, never hardcoded in code, configs, tests, logs, docs, or exposed to `web/` via `NEXT_PUBLIC_*`). Document required variable names without values in `.env.example`.
5. **Test Coverage**: Every module in `src/` and `api/` must have corresponding unit tests in `tests/` (and frontend checks in `web/`).
6. **Protect the Final Test**: **Never** run the final test set or evaluation (`pytest -m final` / `make test-final`) unless the user explicitly asks to run it. Default test runs must exclude final tests (`pytest -m "not final"`).
7. **Declarations Log**: Maintain an up-to-date log of all **models, libraries, datasets, and AI tools** used in this project in [DECLARATIONS.md](./DECLARATIONS.md). Update it whenever any new dependency, model, dataset, or AI tool is introduced or removed.

## Directory Structure
- `data/` — Local datasets (respecting temporal cutoffs, 30-day retention, and Rule 2; `data/raw/` is git-ignored)
- `src/` — Core Python ML/optimization modules (each with matching tests in `tests/`)
- `api/` — FastAPI backend exposing ML, planner, auditor, trend, and copilot endpoints
- `web/` — Next.js + TypeScript + Tailwind CSS + shadcn/ui + Recharts frontend
- `tests/` — pytest / unittest test suite (mark any final-evaluation test with `@pytest.mark.final`)
- `reports/` — Generated outputs, evaluation artifacts, and plans
