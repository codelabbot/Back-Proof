# BackProof — Project Report

**EnCode 'Spend It Right' hackathon** · Generated automatically by `src/report_builder.py` using only numbers from result files on disk. Missing artifacts appear as `Pending`.

> **Important disclaimer:** Past posts suggest, but do not prove, future results.

## 1. Data
- **Source**: Official YouTube Data API v3 REST endpoints only (`channels.list`, `playlistItems.list`, `videos.list` in batches of up to 50). No scraping.
- **Retention & privacy**: Raw responses live under `data/raw/` (git-ignored) and are purged/refreshed within `30` days. API keys live strictly in server-side `.env`.
- **Collected size & date range**: Pending (`reports/collection_summary.json` not generated yet).
- **Split dates & unseen holdout (`config random_seed=42`)**: Pending (`reports/split_metadata.json` not generated yet).

## 2. Method
- **Target**: $z = \log((\text{views}+1)/(\text{usual}+1))$, where `usual` is the median views of the latest `10` posts published at least `7` days earlier via `src.split.history()` (subscriber count excluded from all models).
- **Intel (`src/intel.py`)**: LightGBM quantile models (`0.10, 0.25, 0.50, 0.75, 0.90`) using history-only features + multilingual title embeddings with train-only PCA (plus a `planner_no_title` mode). Split conformal calibration targets `75–85%` coverage on held-out tuning rows.
- **LLM Baseline (`src/llm_baseline.py`)**: Anonymized prompt (caption, date, same 10 prior results; creator name/ID/subscribers blocked). Switch-gated for `final_test` (`100` seen + `100` unseen).
- **Trend Scout (`src/trend.py`)**: `50+` topics frozen strictly from `train`; smoothed growth `(next_4w + 5) / (last_4w + 5)`; LightGBM `lambdarank` backtested on tuning dates.
- **Auditor (`src/auditor.py`)**: Robust z-score 2-week view spike, posting gap vs rhythm, and latest-5 title embedding drift, plus brief fit and avoid-list.
- **Planner (`src/planner.py`)**: OR-Tools CP-SAT optimizer (default budget `Rs 1,000,000`), fixed eligibility (`brief_fit` + `3+` posts in 28d), follower rate-card pricing, `4+` creators, max `2` at `1M+`, max `3` posts and `35%` budget each, separate visible Trend boost and Auditor penalty, `Cautious`/`Balanced`/`Bold` profiles, and placeholder-guarded copilot (`src/copilot.py`) with mandatory Approve button.

## 3. Results (From Result Files Only)
### 3.1 Forecasting & Baselines (Tuning)
| Method | Split | MAE ↓ | 80% Coverage | 80% Width ↓ |
| --- | --- | ---: | ---: | ---: |
| Usual + Train 10–90% range | tuning | Pending | Pending | Pending |
| Intel LightGBM (with title) | tuning_eval | Pending | Pending | Pending |
| Intel LightGBM (no title) | tuning_eval | Pending | Pending | Pending |
| LLM Baseline (tuning) | tuning | Pending | Pending | Pending |
| LLM Baseline (final test) | final_test | Pending | Pending | Pending |

### 3.2 Trend Scout, Auditor & Backtest
- **Trend Scout (`reports/trend_backtest_tuning.json`)**: Pending.
- **Auditor (`reports/auditor_eval.json`)**: Pending.
- **5-week tuning backtest (`reports/backtest_tuning.json`)**: Pending.

## 4. Errors & Known Discrepancies
- **Price-band & Shorts vs long error analysis**: Pending (`reports/intel_tuning.json` not generated yet).
- **LLM parse failures**: Pending.
- **Code audit notes**: `src/intel.py`, `src/trend.py`, and `src/planner.py` do not yet serialize fitted `.pkl` model bundles; `src/candidates.py` is not yet written to auto-load saved predictions for the API. `compute_largest_jump_baseline()` is strictly causal (`i >= usual_window`), and `src/copilot.py` blocks both numeric digits and spelled-out numbers outside placeholders.

## 5. Running Cost
- **Logged copilot calls**: `1`
- **Total tokens logged**: `0`
- **Estimated LLM cost**: $0.000000
- **Mean latency per call**: `0.1 ms`
- **YouTube Data API v3 quota used**: Pending (`reports/collection_summary.json` not found).

## 6. Limits
- **Past posts suggest, but do not prove, future results.** Historical view ratios, topic momentum, and anomaly scores are correlational indicators and cannot guarantee future campaign performance.
- **Observational / API limits**: YouTube Data API v3 exposes no authoritative Shorts flag (`is_short_estimated` is a heuristic). Likes and subscriber counts may be hidden by creators. Single-snapshot collection forces a 30-day maturity cutoff.
- **Rate-card proxy**: Follower-band pricing is a fixed heuristic table, not negotiated creator quotes.
- **Unrun live components**: Metrics marked `Pending` reflect missing live inputs (`data/seed_channels.csv` and server-side `.env`). All ML and API dependencies are pinned in `requirements.txt` and installed in `.venv`. Final-test evaluation has **not** been executed.
- **Human-in-the-loop requirement**: Nothing is spent automatically; the Next.js web UI requires explicit **Approve plan** after any change.
