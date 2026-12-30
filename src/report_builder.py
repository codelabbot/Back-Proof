"""Build reports/final_report.md (<= 6 pages) and reports/saved_predictions_manifest.json.

Rule 2 compliance:
- Every numeric metric in reports/final_report.md comes strictly from real JSON /
  JSONL result files on disk.
- Missing files or metrics are marked explicitly as `Pending` — never fabricated.
- Always includes the disclaimer:
  "Past posts suggest, but do not prove, future results."
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

RESULT_ARTIFACTS: dict[str, str] = {
    "collection_summary": "reports/collection_summary.json",
    "split_metadata": "reports/split_metadata.json",
    "baselines_tuning": "reports/baselines_tuning.json",
    "intel_tuning": "reports/intel_tuning.json",
    "llm_baseline_tuning": "reports/llm_baseline_tuning.json",
    "llm_baseline_final": "reports/llm_baseline_final.json",
    "frozen_topics": "reports/frozen_topics.json",
    "trend_backtest_tuning": "reports/trend_backtest_tuning.json",
    "auditor_eval": "reports/auditor_eval.json",
    "backtest_tuning": "reports/backtest_tuning.json",
    "llm_usage_log": "reports/llm_usage_log.jsonl",
    "approved_plans": "reports/approved_plans.jsonl",
}


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def _read_jsonl_optional(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "Pending"
    return f"{float(val):.{digits}f}"


def _build_manifest(root: Path) -> dict[str, Any]:
    entries: dict[str, dict[str, Any]] = {}
    for key, rel in RESULT_ARTIFACTS.items():
        p = root / rel
        exists = p.exists()
        entries[key] = {
            "path": rel,
            "present": exists,
            "size_bytes": int(p.stat().st_size) if exists else 0,
        }
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": entries,
    }


def _summarize_running_cost(usage_rows: list[dict[str, Any]], coll: dict[str, Any] | None) -> list[str]:
    lines: list[str] = []
    if usage_rows:
        total_tok = sum(int(r.get("total_tokens") or 0) for r in usage_rows)
        costs = [r.get("estimated_cost_usd") for r in usage_rows if isinstance(r.get("estimated_cost_usd"), (int, float))]
        latencies = [float(r["latency_ms"]) for r in usage_rows if isinstance(r.get("latency_ms"), (int, float))]
        total_cost = f"${sum(costs):.6f}" if costs else "Pending (token pricing not set in `config.yaml`)"
        mean_lat = f"{sum(latencies) / len(latencies):.1f} ms" if latencies else "Pending"
        lines.append(f"- **Logged copilot calls**: `{len(usage_rows)}`")
        lines.append(f"- **Total tokens logged**: `{total_tok}`")
        lines.append(f"- **Estimated LLM cost**: {total_cost}")
        lines.append(f"- **Mean latency per call**: `{mean_lat}`")
    else:
        lines.append("- **LLM copilot usage (`reports/llm_usage_log.jsonl`)**: Pending (no calls logged yet).")

    if coll and (coll.get("quota") or {}):
        q = coll["quota"]
        lines.append(
            f"- **YouTube Data API v3 quota used (cumulative)**: `{q.get('cumulative_quota_used', 0)}` units "
            f"(last session: `{q.get('session_quota_used', 0)}`, cache hits: `{q.get('session_cache_hits', 0)}`)."
        )
    else:
        lines.append("- **YouTube Data API v3 quota used**: Pending (`reports/collection_summary.json` not found).")
    return lines


def build_final_report(
    *,
    config_path: str | Path = "config.yaml",
    output_md: str | Path = "reports/final_report.md",
    manifest_json: str | Path = "reports/saved_predictions_manifest.json",
    root_dir: str | Path = ".",
) -> tuple[Path, Path]:
    """Generate the concise <=6-page final report and saved predictions manifest."""
    root = Path(root_dir)
    cfg = _read_yaml(Path(config_path))

    coll = _read_json_optional(root / RESULT_ARTIFACTS["collection_summary"])
    split_meta = _read_json_optional(root / RESULT_ARTIFACTS["split_metadata"])
    baselines = _read_json_optional(root / RESULT_ARTIFACTS["baselines_tuning"])
    intel = _read_json_optional(root / RESULT_ARTIFACTS["intel_tuning"])
    llm_t = _read_json_optional(root / RESULT_ARTIFACTS["llm_baseline_tuning"])
    llm_f = _read_json_optional(root / RESULT_ARTIFACTS["llm_baseline_final"])
    trend = _read_json_optional(root / RESULT_ARTIFACTS["trend_backtest_tuning"])
    auditor = _read_json_optional(root / RESULT_ARTIFACTS["auditor_eval"])
    backtest = _read_json_optional(root / RESULT_ARTIFACTS["backtest_tuning"])
    usage_rows = _read_jsonl_optional(root / RESULT_ARTIFACTS["llm_usage_log"])

    seed = cfg.get("random_seed")
    budget_inr = (cfg.get("budget") or {}).get("default_inr")

    lines: list[str] = [
        "# BackProof — Project Report",
        "",
        "**EnCode 'Spend It Right' hackathon** · Generated automatically by `src/report_builder.py` using only numbers from result files on disk. Missing artifacts appear as `Pending`.",
        "",
        "> **Important disclaimer:** Past posts suggest, but do not prove, future results.",
        "",
        "## 1. Data",
        "- **Source**: Official YouTube Data API v3 REST endpoints only (`channels.list`, `playlistItems.list`, `videos.list` in batches of up to 50). No scraping.",
        "- **Retention & privacy**: Raw responses live under `data/raw/` (git-ignored) and are purged/refreshed within `30` days. API keys live strictly in server-side `.env`.",
    ]
    if coll:
        lines.append(
            f"- **Collected size**: `{coll.get('total_videos')}` videos across `{coll.get('total_collected_channels')}` channels "
            f"(`{coll.get('eligible_channels_count')}` with 40+ posts spanning 12+ months)."
        )
    else:
        lines.append("- **Collected size & date range**: Pending (`reports/collection_summary.json` not generated yet).")
    if split_meta:
        lines.append(f"- **Split dates (`seed={split_meta.get('random_seed')}`)**: `{json.dumps(split_meta.get('dates'))}`.")
        lines.append(f"- **Unseen creator holdout**: `{split_meta.get('unseen_creators_count')}` of `{split_meta.get('total_creators')}` creators.")
    else:
        lines.append(f"- **Split dates & unseen holdout (`config random_seed={seed}`)**: Pending (`reports/split_metadata.json` not generated yet).")

    lines.extend(
        [
            "",
            "## 2. Method",
            f"- **Target**: $z = \\log((\\text{{views}}+1)/(\\text{{usual}}+1))$, where `usual` is the median views of the latest `10` posts published at least `7` days earlier via `src.split.history()` (subscriber count excluded from all models).",
            "- **Intel (`src/intel.py`)**: LightGBM quantile models (`0.10, 0.25, 0.50, 0.75, 0.90`) using history-only features + multilingual title embeddings with train-only PCA (plus a `planner_no_title` mode). Split conformal calibration targets `75–85%` coverage on held-out tuning rows.",
            "- **LLM Baseline (`src/llm_baseline.py`)**: Anonymized prompt (caption, date, same 10 prior results; creator name/ID/subscribers blocked). Switch-gated for `final_test` (`100` seen + `100` unseen).",
            "- **Trend Scout (`src/trend.py`)**: `50+` topics frozen strictly from `train`; smoothed growth `(next_4w + 5) / (last_4w + 5)`; LightGBM `lambdarank` backtested on tuning dates.",
            "- **Auditor (`src/auditor.py`)**: Robust z-score 2-week view spike, posting gap vs rhythm, and latest-5 title embedding drift, plus brief fit and avoid-list.",
            f"- **Planner (`src/planner.py`)**: OR-Tools CP-SAT optimizer (default budget `Rs {budget_inr:,}`), fixed eligibility (`brief_fit` + `3+` posts in 28d), follower rate-card pricing, `4+` creators, max `2` at `1M+`, max `3` posts and `35%` budget each, separate visible Trend boost and Auditor penalty, `Cautious`/`Balanced`/`Bold` profiles, and placeholder-guarded copilot (`src/copilot.py`) with mandatory Approve button.",
            "",
            "## 3. Results (From Result Files Only)",
            "### 3.1 Forecasting & Baselines (Tuning)",
            "| Method | Split | MAE ↓ | 80% Coverage | 80% Width ↓ |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    if baselines and baselines.get("tuning_metrics"):
        bm = baselines["tuning_metrics"]
        lines.append(f"| Usual + Train 10–90% range | tuning | {_fmt(bm.get('mae'))} | {_fmt(bm.get('coverage_80'))} | {_fmt(bm.get('width_80'))} |")
    else:
        lines.append("| Usual + Train 10–90% range | tuning | Pending | Pending | Pending |")

    intel_modes = (intel or {}).get("modes") or {}
    for key, label in (("with_title", "Intel LightGBM (with title)"), ("planner_no_title", "Intel LightGBM (no title)")):
        rep = intel_modes.get(key)
        if rep and rep.get("calibrated_tuning_eval_metrics"):
            cm = rep["calibrated_tuning_eval_metrics"]
            lines.append(f"| {label} | tuning_eval | {_fmt(cm.get('mae'))} | {_fmt(cm.get('coverage_80'))} | {_fmt(cm.get('width_80'))} |")
        else:
            lines.append(f"| {label} | tuning_eval | Pending | Pending | Pending |")

    for label, obj in (("LLM Baseline (tuning)", llm_t), ("LLM Baseline (final test)", llm_f)):
        if obj and obj.get("metrics"):
            lm = obj["metrics"]
            lines.append(f"| {label} | {obj.get('evaluation_split')} | {_fmt(lm.get('mae'))} | {_fmt(lm.get('coverage_80'))} | {_fmt(lm.get('width_80'))} |")
        else:
            lines.append(f"| {label} | {'tuning' if 'tuning' in label else 'final_test'} | Pending | Pending | Pending |")

    lines.extend(["", "### 3.2 Trend Scout, Auditor & Backtest"])
    if trend and trend.get("summary"):
        ts = trend["summary"]
        lines.append(
            f"- **Trend Scout (tuning top-10 in fastest 20%)**: LightGBM=`{_fmt(ts.get('lgbm_mean_hits_in_top_20pct'), 2)}`, "
            f"last month=`{_fmt(ts.get('last_month_fastest_mean_hits_in_top_20pct'), 2)}`, "
            f"random expected=`{_fmt(ts.get('random_expected_mean_hits_in_top_20pct'), 2)}`."
        )
    else:
        lines.append("- **Trend Scout (`reports/trend_backtest_tuning.json`)**: Pending.")

    if auditor and auditor.get("eval_summary"):
        ae = auditor["eval_summary"]
        lines.append(
            f"- **Auditor (20-draw eval, recall@10)**: Auditor=`{_fmt(ae.get('auditor_overall_recall_mean'))}` "
            f"by type `{json.dumps(ae.get('auditor_recall_by_type'))}` vs Largest-jump baseline=`{_fmt(ae.get('baseline_overall_recall_mean'))}`."
        )
    else:
        lines.append("- **Auditor (`reports/auditor_eval.json`)**: Pending.")

    if backtest and backtest.get("clean_summary"):
        lines.append(f"- **5-week tuning backtest (`clean_summary`)**: `{json.dumps(backtest['clean_summary'])}`.")
        lines.append(f"- **20% pre-plan Auditor stress test**: `{json.dumps((backtest.get('auditor_stress_test') or {}).get('summary'))}`.")
    else:
        lines.append("- **5-week tuning backtest (`reports/backtest_tuning.json`)**: Pending.")

    lines.extend(["", "## 4. Errors & Known Discrepancies"])
    if intel_modes:
        for key in ("with_title", "planner_no_title"):
            rep = intel_modes.get(key)
            if rep and rep.get("error_analysis"):
                lines.append(f"- **`{key}` by price band**: `{json.dumps(rep['error_analysis'].get('by_price_band'))}`.")
                lines.append(f"- **`{key}` by format (Shorts vs long)**: `{json.dumps(rep['error_analysis'].get('by_format'))}`.")
    else:
        lines.append("- **Price-band & Shorts vs long error analysis**: Pending (`reports/intel_tuning.json` not generated yet).")

    if llm_t:
        lines.append(f"- **LLM tuning parse failures**: `{llm_t.get('parse_failures')}`.")
    else:
        lines.append("- **LLM parse failures**: Pending.")

    lines.extend(
        [
            "- **Code audit notes**: `src/intel.py`, `src/trend.py`, and `src/planner.py` do not yet serialize fitted `.pkl` model bundles; `src/candidates.py` is not yet written to auto-load saved predictions for the API. `compute_largest_jump_baseline()` is strictly causal (`i >= usual_window`), and `src/copilot.py` blocks both numeric digits and spelled-out numbers outside placeholders.",
            "",
            "## 5. Running Cost",
        ]
    )
    lines.extend(_summarize_running_cost(usage_rows, coll))

    lines.extend(
        [
            "",
            "## 6. Limits",
            "- **Past posts suggest, but do not prove, future results.** Historical view ratios, topic momentum, and anomaly scores are correlational indicators and cannot guarantee future campaign performance.",
            "- **Observational / API limits**: YouTube Data API v3 exposes no authoritative Shorts flag (`is_short_estimated` is a heuristic). Likes and subscriber counts may be hidden by creators. Single-snapshot collection forces a 30-day maturity cutoff.",
            "- **Rate-card proxy**: Follower-band pricing is a fixed heuristic table, not negotiated creator quotes.",
            "- **Unrun live components**: Metrics marked `Pending` reflect missing live inputs (`data/seed_channels.csv` and server-side `.env`). All ML and API dependencies are pinned in `requirements.txt` and installed in `.venv`. Final-test evaluation has **not** been executed.",
            "- **Human-in-the-loop requirement**: Nothing is spent automatically; the Next.js web UI requires explicit **Approve plan** after any change.",
            "",
        ]
    )

    out_md_path = Path(output_md)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines), encoding="utf-8")

    manifest = _build_manifest(root)
    out_manifest_path = Path(manifest_json)
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_md_path, out_manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build reports/final_report.md and saved predictions manifest.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="reports/final_report.md")
    parser.add_argument("--manifest", default="reports/saved_predictions_manifest.json")
    args = parser.parse_args(argv)

    md_path, man_path = build_final_report(
        config_path=args.config,
        output_md=args.output,
        manifest_json=args.manifest,
    )
    print(f"Generated {md_path} and {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
