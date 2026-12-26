"""Unit tests for src/report_builder.py (compatible with unittest and pytest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from src.report_builder import build_final_report


class TestReportBuilder(unittest.TestCase):
    def test_missing_results_show_pending_and_disclaimer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.yaml"
            cfg.write_text(yaml.safe_dump({"random_seed": 42, "budget": {"default_inr": 1_000_000}}), encoding="utf-8")
            md_path, man_path = build_final_report(
                config_path=cfg,
                output_md=root / "final_report.md",
                manifest_json=root / "manifest.json",
                root_dir=root,
            )
            text = md_path.read_text(encoding="utf-8")
            self.assertIn("Past posts suggest, but do not prove, future results.", text)
            self.assertIn("Pending", text)
            man = json.loads(man_path.read_text(encoding="utf-8"))
            self.assertFalse(man["artifacts"]["baselines_tuning"]["present"])

    def test_populates_real_numbers_from_result_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rep_dir = root / "reports"
            rep_dir.mkdir()
            (rep_dir / "baselines_tuning.json").write_text(
                json.dumps({"tuning_metrics": {"mae": 0.4321, "coverage_80": 0.8012, "width_80": 1.1234}}),
                encoding="utf-8",
            )
            (rep_dir / "llm_usage_log.jsonl").write_text(
                json.dumps({"total_tokens": 250, "estimated_cost_usd": 0.0025, "latency_ms": 120.0}) + "\n",
                encoding="utf-8",
            )
            cfg = root / "config.yaml"
            cfg.write_text(yaml.safe_dump({"random_seed": 42, "budget": {"default_inr": 1_000_000}}), encoding="utf-8")
            md_path, man_path = build_final_report(
                config_path=cfg,
                output_md=root / "final_report.md",
                manifest_json=root / "manifest.json",
                root_dir=root,
            )
            text = md_path.read_text(encoding="utf-8")
            self.assertIn("0.4321", text)
            self.assertIn("0.8012", text)
            self.assertIn("`250`", text)
            self.assertIn("$0.002500", text)
            man = json.loads(man_path.read_text(encoding="utf-8"))
            self.assertTrue(man["artifacts"]["baselines_tuning"]["present"])


if __name__ == "__main__":
    unittest.main()
