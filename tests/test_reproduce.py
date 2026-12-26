"""Unit tests for src/reproduce.py (compatible with unittest and pytest)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.reproduce import reproduce_results


class TestReproduce(unittest.TestCase):
    def test_missing_data_skips_honestly_and_never_runs_final_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.yaml"
            cfg.write_text(
                yaml.safe_dump(
                    {
                        "random_seed": 42,
                        "dates": {"prediction_date": None},
                        "youtube_collection": {
                            "seed_channels_path": str(root / "seed.csv"),
                            "output_csv": str(root / "videos.csv"),
                            "report_json": str(root / "coll.json"),
                        },
                        "split": {
                            "collection_date": None,
                            "metadata_path": str(root / "split_metadata.json"),
                        },
                        "baselines": {"output_json": str(root / "baselines.json")},
                        "intel": {"output_json": str(root / "intel.json")},
                        "llm_baseline": {"output_tuning_json": str(root / "llm.json")},
                        "trend": {
                            "frozen_topics_path": str(root / "topics.json"),
                            "output_json": str(root / "trend.json"),
                        },
                        "auditor": {"output_json": str(root / "auditor.json")},
                        "backtest": {"output_json": str(root / "backtest.json")},
                        "reproduce": {
                            "models_dir": str(root / "models"),
                            "status_json": str(root / "status.json"),
                        },
                    }
                ),
                encoding="utf-8",
            )
            res = reproduce_results(
                config_path=cfg,
                env_path=root / ".env",
                data_note_path=root / "data_note.md",
                day7_summary_path=root / "day7_summary.md",
            )
            self.assertFalse(res["final_test_executed"])
            self.assertEqual(res["steps"]["final_test"]["status"], "skipped_protected")
            self.assertEqual(res["steps"]["baselines_tuning"]["status"], "skipped_missing_input")
            self.assertEqual(res["steps"]["saved_models"]["status"], "missing")
            self.assertTrue((root / "data_note.md").exists())
            self.assertTrue((root / "day7_summary.md").exists())
            self.assertTrue((root / "status.json").exists())

    def test_rebuilds_split_and_baselines_when_data_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            start = date(2026, 3, 20)
            rows = []
            for c in range(10):
                cid = f"UC{c:02d}"
                for p in range(25):
                    pub = start + timedelta(days=p * 10)
                    views = max(0, int(round(1000 * math.exp(float(rng.normal(0.0, 0.2))))))
                    rows.append(
                        {
                            "video_id": f"{cid}_v{p}",
                            "channel_id": cid,
                            "publish_date": pub.isoformat(),
                            "views": views,
                            "collection_date": "2026-12-26",
                        }
                    )
            videos_path = root / "videos.csv"
            pd.DataFrame(rows).to_csv(videos_path, index=False)

            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "intel_q50.pkl").write_bytes(b"placeholder")

            cfg = root / "config.yaml"
            cfg.write_text(
                yaml.safe_dump(
                    {
                        "random_seed": 42,
                        "dates": {"prediction_date": None},
                        "youtube_collection": {
                            "seed_channels_path": str(root / "seed.csv"),
                            "output_csv": str(videos_path),
                            "report_json": str(root / "coll.json"),
                        },
                        "split": {
                            "collection_date": "2026-12-26",
                            "metadata_path": str(root / "split_metadata.json"),
                        },
                        "baselines": {"output_json": str(root / "baselines.json")},
                        "reproduce": {
                            "models_dir": str(models_dir),
                            "status_json": str(root / "status.json"),
                        },
                    }
                ),
                encoding="utf-8",
            )
            res = reproduce_results(
                config_path=cfg,
                env_path=root / ".env",
                data_note_path=root / "data_note.md",
                day7_summary_path=root / "day7_summary.md",
            )
            self.assertFalse(res["final_test_executed"])
            self.assertEqual(res["steps"]["split_metadata"]["status"], "rebuilt")
            self.assertEqual(res["steps"]["baselines_tuning"]["status"], "rebuilt")
            self.assertEqual(res["steps"]["saved_models"]["status"], "found")
            self.assertTrue((root / "baselines.json").exists())
            saved = json.loads((root / "baselines.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["evaluation_split"], "tuning")


if __name__ == "__main__":
    unittest.main()
