"""Unit tests for src/day7_summary.py (compatible with unittest and pytest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from src.day7_summary import generate_day7_summary


class TestDay7Summary(unittest.TestCase):
    def test_pending_when_reports_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.yaml"
            cfg.write_text(
                yaml.safe_dump(
                    {
                        "random_seed": 42,
                        "baselines": {"output_json": str(root / "b.json")},
                        "intel": {"output_json": str(root / "i.json")},
                        "llm_baseline": {"output_tuning_json": str(root / "l.json")},
                        "split": {"metadata_path": str(root / "s.json")},
                    }
                ),
                encoding="utf-8",
            )
            out = root / "day7_summary.md"
            generate_day7_summary(config_path=cfg, output_path=out)
            text = out.read_text(encoding="utf-8")
            self.assertIn("Pending", text)
            self.assertIn("Final test has NOT been executed", text)
            self.assertIn("Usual + Train 10–90% range", text)
            self.assertIn("LightGBM Quantile (planner, no title)", text)
            self.assertIn("LLM Baseline", text)

    def test_renders_exact_metrics_from_json_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_path = root / "b.json"
            b_path.write_text(
                json.dumps(
                    {
                        "tuning_metrics": {"n_rows": 120, "mae": 0.45, "coverage_80": 0.79, "width_80": 1.2},
                        "quantile_range_baseline": {"constant_width": 1.2},
                    }
                ),
                encoding="utf-8",
            )
            i_path = root / "i.json"
            i_path.write_text(
                json.dumps(
                    {
                        "modes": {
                            "with_title": {
                                "calibrated_tuning_eval_metrics": {"n_rows": 60, "mae": 0.38, "coverage_80": 0.80, "width_80": 1.05},
                                "bootstrap_mae_improvement_vs_usual": {"point_estimate": 0.07, "ci_low": 0.02, "ci_high": 0.12},
                                "conformal": {"q_hat": 0.04, "n_cal": 60, "in_target_coverage_band": True},
                            },
                            "planner_no_title": {
                                "calibrated_tuning_eval_metrics": {"n_rows": 60, "mae": 0.41, "coverage_80": 0.82, "width_80": 1.12},
                                "bootstrap_mae_improvement_vs_usual": {"point_estimate": 0.04, "ci_low": -0.01, "ci_high": 0.09},
                                "conformal": {"q_hat": 0.05, "n_cal": 60, "in_target_coverage_band": True},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            l_path = root / "l.json"
            l_path.write_text(
                json.dumps(
                    {
                        "model_name": "test-llm",
                        "evaluation_split": "tuning",
                        "metrics": {"n_rows": 200, "mae": 0.52, "coverage_80": 0.71, "width_80": 0.95},
                        "bootstrap_mae_improvement_vs_usual": {"point_estimate": -0.07, "ci_low": -0.14, "ci_high": 0.0},
                        "sample_summary": {"n_seen": 200, "n_unseen": 0, "total": 200},
                        "parse_failures": 2,
                    }
                ),
                encoding="utf-8",
            )
            cfg = root / "config.yaml"
            cfg.write_text(
                yaml.safe_dump(
                    {
                        "random_seed": 42,
                        "baselines": {"output_json": str(b_path)},
                        "intel": {"output_json": str(i_path)},
                        "llm_baseline": {"output_tuning_json": str(l_path)},
                        "split": {"metadata_path": str(root / "missing_s.json")},
                    }
                ),
                encoding="utf-8",
            )
            out = root / "day7_summary.md"
            generate_day7_summary(config_path=cfg, output_path=out)
            text = out.read_text(encoding="utf-8")
            self.assertIn("0.4500", text)
            self.assertIn("0.3800", text)
            self.assertIn("0.4100", text)
            self.assertIn("0.5200", text)
            self.assertIn("test-llm", text)
            self.assertIn("0.0700 [0.0200, 0.1200]", text)
            self.assertIn("parse failures: `2`", text)


if __name__ == "__main__":
    unittest.main()
