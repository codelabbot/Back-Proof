# BackProof — Day 7 Summary (Tuning Comparison)

Generated automatically by `src/day7_summary.py`. Target: `z = log((views + 1) / (usual + 1))`. Seed: `42`. **Final test has NOT been executed** (protected under Rule 6).

## Method Comparison (Tuning Only)
| Method | Split | n_rows | MAE ↓ | 80% Coverage | 80% Width ↓ | MAE Improvement vs Usual (95% Creator CI) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Usual + Train 10–90% range | tuning | Pending | Pending | Pending | Pending | Reference |
| LightGBM Quantile (with title + PCA) | tuning_eval | Pending | Pending | Pending | Pending | Pending |
| LightGBM Quantile (planner, no title) | tuning_eval | Pending | Pending | Pending | Pending | Pending |
| LLM Baseline (anonymized, 200 posts) | tuning | Pending | Pending | Pending | Pending | Pending |

## Key Checks & Calibration
- **Conformal calibration (75–85% target)**: Pending (`reports/intel_tuning.json` not yet generated).
- **LLM baseline (200 tuning posts, no creator name)**: Pending (`reports/llm_baseline_tuning.json` not yet generated).
- **Split dates & unseen creators**: Pending (`reports/split_metadata.json` not yet generated).

## Current Blockers (Why Metrics Show `Pending`)
- Missing `data/seed_channels.csv` and `.env` (`YOUTUBE_API_KEY`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_API_BASE_URL`).
- Missing packages in current Python environment: `lightgbm`, `sentence-transformers`, `ortools`, `python-dotenv`, `pytest`.
- No real YouTube data collected yet, so no model training, conformal tuning, or LLM run has occurred.

## Run Order Once Inputs Are Ready
1. Install missing packages: `python -m pip install -r requirements.txt`
2. Collect & split: `python -m src.collect` → `python -m src.split` → `python -m src.data_note`
3. Evaluate on tuning only: `python -m src.baselines` → `python -m src.intel` → `python -m src.llm_baseline`
4. Refresh this page: `python -m src.day7_summary`
5. Run final test **only** when explicitly approved (`--confirm-final` / `CONFIRM_FINAL=1`).
