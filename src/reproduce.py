"""Rebuild BackProof non-final results and reports from saved models and artifacts.

Rule 2 & Rule 6 compliance:
- Never runs the final test (`final_test` is strictly excluded).
- Never fabricates missing metrics or pretends missing saved models exist.
- Regenerates reports/data_note.md and reports/day7_summary.md from real files
  on disk, rebuilds split & tuning baselines when data is present, checks saved
  model files in `reproduce.models_dir`, and records status in
  reports/reproduce_status.json.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.baselines import (
    evaluate_baselines_on_tuning,
    load_baselines_config,
    prepare_scored_dataset,
)
from src.data_note import generate_data_note
from src.day7_summary import generate_day7_summary
from src.split import assign_splits, load_split_config, save_split_metadata


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _discover_saved_models(models_dir: Path) -> list[str]:
    if not models_dir.exists():
        return []
    found = sorted(
        p.as_posix()
        for ext in ("*.pkl", "*.joblib", "*.txt", "*.model", "*.json")
        for p in models_dir.glob(ext)
    )
    return found


def reproduce_results(
    *,
    config_path: str | Path = "config.yaml",
    env_path: str | Path = ".env",
    data_note_path: str | Path = "reports/data_note.md",
    day7_summary_path: str | Path = "reports/day7_summary.md",
    status_path: str | Path | None = None,
) -> dict[str, Any]:
    """Rebuild main non-final results strictly from config.yaml and saved artifacts."""
    cfg_path = Path(config_path)
    raw_cfg = _load_yaml(cfg_path)
    split_cfg = load_split_config(cfg_path)
    base_cfg = load_baselines_config(cfg_path)

    rc = raw_cfg.get("reproduce") or {}
    models_dir = Path(rc.get("models_dir", "models"))
    out_status = Path(status_path) if status_path else Path(rc.get("status_json", "reports/reproduce_status.json"))

    steps: dict[str, dict[str, Any]] = {
        "final_test": {
            "status": "skipped_protected",
            "reason": "Rule 6: reproduce never executes the final test.",
        }
    }

    saved_models = _discover_saved_models(models_dir)
    steps["saved_models"] = {
        "status": "found" if saved_models else "missing",
        "models_dir": models_dir.as_posix(),
        "files": saved_models,
    }

    # Check collected data & rebuild split / tuning baselines if dataset exists.
    if split_cfg.input_csv.exists():
        df = pd.read_csv(split_cfg.input_csv)
        _, split_meta = assign_splits(df, split_cfg)
        save_split_metadata(split_meta, split_cfg.metadata_path)
        steps["split_metadata"] = {
            "status": "rebuilt",
            "path": split_cfg.metadata_path.as_posix(),
        }

        scored_df, _ = prepare_scored_dataset(df, split_cfg)
        base_rep = evaluate_baselines_on_tuning(scored_df, base_cfg)
        base_cfg.output_json.parent.mkdir(parents=True, exist_ok=True)
        base_cfg.output_json.write_text(json.dumps(base_rep, indent=2), encoding="utf-8")
        steps["baselines_tuning"] = {
            "status": "rebuilt",
            "path": base_cfg.output_json.as_posix(),
        }
    else:
        steps["split_metadata"] = {
            "status": "skipped_missing_input",
            "missing": split_cfg.input_csv.as_posix(),
        }
        steps["baselines_tuning"] = {
            "status": "skipped_missing_input",
            "missing": split_cfg.input_csv.as_posix(),
        }

    # Check existing non-final computed reports produced from saved models/APIs.
    expected_artifacts = {
        "intel_tuning": Path((raw_cfg.get("intel") or {}).get("output_json", "reports/intel_tuning.json")),
        "llm_baseline_tuning": Path((raw_cfg.get("llm_baseline") or {}).get("output_tuning_json", "reports/llm_baseline_tuning.json")),
        "frozen_topics": Path((raw_cfg.get("trend") or {}).get("frozen_topics_path", "reports/frozen_topics.json")),
        "trend_backtest_tuning": Path((raw_cfg.get("trend") or {}).get("output_json", "reports/trend_backtest_tuning.json")),
        "auditor_eval": Path((raw_cfg.get("auditor") or {}).get("output_json", "reports/auditor_eval.json")),
        "backtest_tuning": Path((raw_cfg.get("backtest") or {}).get("output_json", "reports/backtest_tuning.json")),
    }
    for name, path in expected_artifacts.items():
        steps[name] = {
            "status": "present" if path.exists() else "missing",
            "path": path.as_posix(),
        }

    # Always regenerate Markdown summaries from real files on disk.
    dn_out = generate_data_note(config_path=cfg_path, output_path=data_note_path, env_path=env_path)
    steps["data_note"] = {"status": "rebuilt", "path": dn_out.as_posix()}

    d7_out = generate_day7_summary(config_path=cfg_path, output_path=day7_summary_path)
    steps["day7_summary"] = {"status": "rebuilt", "path": d7_out.as_posix()}

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": raw_cfg.get("random_seed"),
        "final_test_executed": False,
        "steps": steps,
    }
    out_status.parent.mkdir(parents=True, exist_ok=True)
    out_status.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild BackProof non-final reports and results from saved models (never runs final test)."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--env", default=".env", help="Path to .env file")
    args = parser.parse_args(argv)

    res = reproduce_results(config_path=args.config, env_path=args.env)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
