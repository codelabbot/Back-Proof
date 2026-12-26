"""Generate a one-page Day 7 summary comparing all BackProof methods.

Rule 2 compliance:
- Populates every numeric result ONLY from generated JSON artifacts under reports/.
- Never fabricates metrics; missing runs are shown explicitly as Pending.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "Pending"
    return f"{float(val):.{digits}f}"


def _fmt_ci(ci: dict[str, Any] | None, digits: int = 4) -> str:
    if not ci:
        return "Pending"
    return f"{_fmt_num(ci.get('point_estimate'), digits)} [{_fmt_num(ci.get('ci_low'), digits)}, {_fmt_num(ci.get('ci_high'), digits)}]"


def build_day7_summary(
    *,
    config: dict[str, Any],
    baselines: dict[str, Any] | None,
    intel: dict[str, Any] | None,
    llm: dict[str, Any] | None,
    split_meta: dict[str, Any] | None,
) -> str:
    """Render a concise one-page Markdown summary comparing all methods on tuning."""
    seed = config.get("random_seed")
    rows: list[tuple[str, str, str, str, str, str, str]] = []

    # (a) Usual + (b) Quantile range baseline
    if baselines and baselines.get("tuning_metrics"):
        bm = baselines["tuning_metrics"]
        qr = baselines.get("quantile_range_baseline") or {}
        rows.append(
            (
                "Usual + Train 10–90% range",
                "tuning",
                str(bm.get("n_rows", "Pending")),
                _fmt_num(bm.get("mae")),
                _fmt_num(bm.get("coverage_80")),
                _fmt_num(qr.get("constant_width", bm.get("width_80"))),
                "Reference (0.0000)",
            )
        )
    else:
        rows.append(("Usual + Train 10–90% range", "tuning", "Pending", "Pending", "Pending", "Pending", "Reference"))

    # (c) & (d) LightGBM quantile models (with_title, planner_no_title)
    modes = (intel or {}).get("modes") or {}
    for key, label in (
        ("with_title", "LightGBM Quantile (with title + PCA)"),
        ("planner_no_title", "LightGBM Quantile (planner, no title)"),
    ):
        rep = modes.get(key)
        if rep and rep.get("calibrated_tuning_eval_metrics"):
            cm = rep["calibrated_tuning_eval_metrics"]
            rows.append(
                (
                    label,
                    "tuning_eval",
                    str(cm.get("n_rows", "Pending")),
                    _fmt_num(cm.get("mae")),
                    _fmt_num(cm.get("coverage_80")),
                    _fmt_num(cm.get("width_80")),
                    _fmt_ci(rep.get("bootstrap_mae_improvement_vs_usual")),
                )
            )
        else:
            rows.append((label, "tuning_eval", "Pending", "Pending", "Pending", "Pending", "Pending"))

    # (e) Anonymized LLM baseline
    if llm and llm.get("metrics"):
        lm = llm["metrics"]
        rows.append(
            (
                f"LLM Baseline (`{llm.get('model_name', 'unknown')}`)",
                str(llm.get("evaluation_split", "tuning")),
                str(lm.get("n_rows", "Pending")),
                _fmt_num(lm.get("mae")),
                _fmt_num(lm.get("coverage_80")),
                _fmt_num(lm.get("width_80")),
                _fmt_ci(llm.get("bootstrap_mae_improvement_vs_usual")),
            )
        )
    else:
        rows.append(("LLM Baseline (anonymized, 200 posts)", "tuning", "Pending", "Pending", "Pending", "Pending", "Pending"))

    lines = [
        "# BackProof — Day 7 Summary (Tuning Comparison)",
        "",
        "Generated automatically by `src/day7_summary.py`. Target: `z = log((views + 1) / (usual + 1))`. "
        f"Seed: `{seed}`. **Final test has NOT been executed** (protected under Rule 6).",
        "",
        "## Method Comparison (Tuning Only)",
        "| Method | Split | n_rows | MAE ↓ | 80% Coverage | 80% Width ↓ | MAE Improvement vs Usual (95% Creator CI) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} |")

    lines.extend(["", "## Key Checks & Calibration"])
    if intel and modes:
        for key in ("with_title", "planner_no_title"):
            rep = modes.get(key)
            if rep:
                conf = rep.get("conformal") or {}
                lines.append(
                    f"- **`{key}` conformal calibration**: `q_hat={_fmt_num(conf.get('q_hat'))}`, "
                    f"`n_cal={conf.get('n_cal')}`, in 75–85% band: `{conf.get('in_target_coverage_band')}`."
                )
    else:
        lines.append("- **Conformal calibration (75–85% target)**: Pending (`reports/intel_tuning.json` not yet generated).")

    if llm:
        lines.append(
            f"- **LLM anonymization & sampling**: `{llm.get('sample_summary')}`, "
            f"parse failures: `{llm.get('parse_failures')}`."
        )
    else:
        lines.append("- **LLM baseline (200 tuning posts, no creator name)**: Pending (`reports/llm_baseline_tuning.json` not yet generated).")

    if split_meta:
        lines.append(
            f"- **Split dates**: `{split_meta.get('dates')}` | "
            f"Unseen creators held out: `{split_meta.get('unseen_creators_count')}`."
        )
    else:
        lines.append("- **Split dates & unseen creators**: Pending (`reports/split_metadata.json` not yet generated).")

    lines.extend(
        [
            "",
            "## Current Blockers (Why Metrics Show `Pending`)",
            "- Missing `data/seed_channels.csv` and `.env` (`YOUTUBE_API_KEY`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_API_BASE_URL`).",
            "- Missing packages in current Python environment: `lightgbm`, `sentence-transformers`, `ortools`, `python-dotenv`, `pytest`.",
            "- No real YouTube data collected yet, so no model training, conformal tuning, or LLM run has occurred.",
            "",
            "## Run Order Once Inputs Are Ready",
            "1. Install missing packages: `python -m pip install -r requirements.txt`",
            "2. Collect & split: `python -m src.collect` → `python -m src.split` → `python -m src.data_note`",
            "3. Evaluate on tuning only: `python -m src.baselines` → `python -m src.intel` → `python -m src.llm_baseline`",
            "4. Refresh this page: `python -m src.day7_summary`",
            "5. Run final test **only** when explicitly approved (`--confirm-final` / `CONFIRM_FINAL=1`).",
            "",
        ]
    )
    return "\n".join(lines)


def generate_day7_summary(
    *,
    config_path: str | Path = "config.yaml",
    output_path: str | Path = "reports/day7_summary.md",
) -> Path:
    cfg = _read_yaml(Path(config_path))
    bc = cfg.get("baselines") or {}
    ic = cfg.get("intel") or {}
    lc = cfg.get("llm_baseline") or {}
    sc = cfg.get("split") or {}

    content = build_day7_summary(
        config=cfg,
        baselines=_read_json_optional(Path(bc.get("output_json", "reports/baselines_tuning.json"))),
        intel=_read_json_optional(Path(ic.get("output_json", "reports/intel_tuning.json"))),
        llm=_read_json_optional(Path(lc.get("output_tuning_json", "reports/llm_baseline_tuning.json"))),
        split_meta=_read_json_optional(Path(sc.get("metadata_path", "reports/split_metadata.json"))),
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate one-page Day 7 comparison summary.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--output", default="reports/day7_summary.md", help="Output Markdown path")
    args = parser.parse_args(argv)
    out = generate_day7_summary(config_path=args.config, output_path=args.output)
    print(f"Generated {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
