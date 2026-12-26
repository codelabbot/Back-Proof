# Declarations Log — BackProof

EnCode 'Spend It Right' hackathon. Per project Rule 7, log every **model**, **library**, **dataset**, and **AI tool** used in this project. Do not invent entries or unverified version numbers.

## Models
| Model | Purpose | Source / License | Date Added | Notes |
| --- | --- | --- | --- | --- |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (configured default) | Multilingual title embeddings for `src/intel.py` (reduced with train-only PCA) | Hugging Face / sentence-transformers (verify license on download) | 2026-12-26 | Configured in `config.yaml`; not yet downloaded or run |
| LightGBM quantile regressors (0.10, 0.25, 0.50, 0.75, 0.90) | Predicting conditional quantiles of target `z` in `src/intel.py` | Local training on project data | 2026-12-26 | Not yet trained (`lightgbm` not installed yet) |
| External LLM baseline (TBD model configured in `.env` / `config.yaml`) | Zero-/few-shot anonymized baseline in `src/llm_baseline.py` | TBD (API provider not configured yet) | 2026-12-26 | Not yet run (`LLM_API_KEY` not configured) |

## Libraries
| Library | Purpose | Version | Date Added | Notes |
| --- | --- | --- | --- | --- |
| pandas | Data manipulation and analysis | 3.1.1 (installed; unpinned in `requirements.txt`) | 2026-12-26 | Listed in `requirements.txt` |
| numpy | Numerical arrays, quantiles, and creator cluster bootstrap | 2.5.4 (installed; unpinned in `requirements.txt`) | 2026-12-26 | Added for `src/baselines.py` |
| scikit-learn | PCA fitted on training embeddings only (`src/intel.py`) | 1.9.1 (installed; unpinned in `requirements.txt`) | 2026-12-26 | Added for `src/intel.py` |
| LightGBM | Gradient boosting prediction model | TBD (not yet installed) | 2026-12-26 | Listed in `requirements.txt` |
| sentence-transformers | Text embeddings for campaign/creator matching | TBD (not yet installed) | 2026-12-26 | Listed in `requirements.txt` |
| OR-Tools | Budget allocation optimization | TBD (unpinned) | 2026-12-26 | Listed in `requirements.txt` |
| Streamlit | Interactive app UI | 1.67.0 (installed; unpinned in `requirements.txt`) | 2026-12-26 | Listed in `requirements.txt` |
| Altair | Interactive view-range and value-decomposition charts on Planner page | 6.3.0 (installed; transitive dep of Streamlit) | 2026-12-26 | Added for `app/app_pages/planner_page.py` |
| pytest | Automated test suite | TBD (unpinned) | 2026-12-26 | Listed in `requirements.txt` |
| PyYAML | Reading `config.yaml` | 6.0.3 (installed; unpinned in `requirements.txt`) | 2026-12-26 | Supports Rule 3 |
| python-dotenv | Loading secrets from `.env` | TBD (not yet installed) | 2026-12-26 | Supports Rule 4 |
| requests | Official YouTube Data API v3 REST calls in `src/collect.py` | 2.34.2 (installed; unpinned in `requirements.txt`) | 2026-12-26 | Added for `src/collect.py` |

## Datasets
| Dataset | Source | Date Range / Cutoff | Date Added | Notes |
| --- | --- | --- | --- | --- |
| YouTube channel & video metadata (pending collection) | Official YouTube Data API v3 (`channels.list`, `playlistItems.list`, `videos.list`) | Pending (`data/seed_channels.csv` and `YOUTUBE_API_KEY` not yet provided) | 2026-12-26 | No scraping. Raw data kept out of git (`data/raw/`), delete or refresh within 30 days. |

## AI Tools
| Tool / Model | Role / Usage | Date | Notes |
| --- | --- | --- | --- |
| Antigravity (Gemini Helium (High)) | Initial workspace scaffolding (`AGENTS.md`, folders, `requirements.txt`, `Makefile`, `config.yaml`, `DECLARATIONS.md`, `.env.example`, `.gitignore`) | 2026-12-26 | Project setup |
| Antigravity (Gemini Helium (High)) | Wrote `src/collect.py` and `tests/test_collect.py` and updated config/gitignore/declarations | 2026-12-26 | Official YouTube Data API v3 collector |
| Antigravity (Gemini Helium (High)) | Wrote `src/split.py` and `tests/test_split.py` and updated `config.yaml` split settings | 2026-12-26 | Temporal/unseen-creator splits and leak-free `history()` |
| Antigravity (Gemini Helium (High)) | Wrote `src/data_note.py`, `tests/test_data_note.py`, and generated `reports/data_note.md` from current workspace artifacts | 2026-12-26 | Code-generated data note (no fabricated metrics) |
| Antigravity (Gemini Helium (High)) | Wrote `src/baselines.py` and `tests/test_baselines.py` and updated `config.yaml`/`requirements.txt` | 2026-12-26 | Log-ratio target, usual & quantile baselines, tuning-only metrics, creator bootstrap |
| Antigravity (Gemini Helium (High)) | Wrote `src/intel.py` and `tests/test_intel.py` and updated `config.yaml`/`requirements.txt` | 2026-12-26 | Quantile LightGBM pipeline, train-only PCA, conformal calibration, no-title mode, error analysis |
| Antigravity (Gemini Helium (High)) | Wrote `src/llm_baseline.py`, `tests/test_llm_baseline.py`, `src/day7_summary.py`, `tests/test_day7_summary.py`, and generated `reports/day7_summary.md` | 2026-12-26 | Anonymized LLM baseline + code-generated Day 7 comparison summary |
| Antigravity (Gemini Helium (High)) | Wrote `src/trend.py` and `tests/test_trend.py` and updated `config.yaml` | 2026-12-26 | Frozen 50+ topic discovery, smoothed growth, LightGBM topic ranker, tuning backtest |
| Antigravity (Gemini Helium (High)) | Wrote `src/auditor.py` and `tests/test_auditor.py` and updated `config.yaml` | 2026-12-26 | Creator trust auditor, brief fit, avoid-list, 20-draw anomaly injection eval |
| Antigravity (Gemini Helium (High)) | Wrote `src/planner.py` and `tests/test_planner.py` and updated `config.yaml` | 2026-12-26 | OR-Tools budget optimizer, publish probability model, disagreement log, profiles |
| Antigravity (Gemini Helium (High)) | Wrote `src/backtest.py` and `tests/test_backtest.py` and updated `config.yaml` | 2026-12-26 | 5-week tuning-only backtest, baselines, ablations, 20% pre-plan Auditor test |
| Antigravity (Gemini Helium (High)) | Wrote `src/copilot.py`, `app/streamlit_app.py`, `tests/test_copilot.py`, and `tests/test_app.py` | 2026-12-26 | Placeholder-guarded LLM copilot, usage logging, Streamlit planner UI with approval gate |
| Antigravity (Gemini Helium (High)) | Wrote `src/reproduce.py`, `tests/test_reproduce.py`, added `make reproduce`, fixed `Makefile` app path & `src/auditor.py` `final_test` filter | 2026-12-26 | Reproducibility runner + leakage/hardcoded audit |
| Antigravity (Gemini Helium (High)) | Prepared Streamlit Cloud deployment configs, `README.md`, `scripts/download_data.py`, `src/report_builder.py`, `tests/test_report_builder.py`, `reports/final_report.md`, and `reports/demo_script.md` | 2026-12-26 | Submission & deployment packaging (numbers from result files only) |
| Antigravity (Gemini Helium (High)) | Upgraded to multi-page Streamlit 1.67.0 webapp (`app/ui_helpers.py`, `app/app_pages/*`, dual-mode `.streamlit/config.toml` theme, Altair charts) and expanded `tests/test_app.py` | 2026-12-26 | Polished production webapp |
| Antigravity (Gemini Helium (High)) | Added `pyproject.toml`, `.github/workflows/ci.yml`, `models/.gitkeep`, `data/seed_channels.csv.example`, and structured `README.md` with architecture diagram and repo tree | 2026-12-26 | Production repository structure & CI |
