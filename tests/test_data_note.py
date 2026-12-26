"""Unit tests for src/data_note.py (compatible with unittest and pytest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from src.data_note import generate_data_note


class TestDataNote(unittest.TestCase):
    def test_missing_artifacts_reported_without_fabrication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "random_seed": 77,
                        "dates": {"prediction_date": None},
                        "youtube_collection": {
                            "seed_channels_path": str(root / "seed.csv"),
                            "output_csv": str(root / "videos.csv"),
                            "report_json": str(root / "collection_summary.json"),
                            "batch_size": 50,
                            "max_cache_age_days": 30,
                            "min_posts_threshold": 40,
                            "min_span_days": 365,
                            "shorts_strict_max_seconds": 60,
                            "shorts_extended_max_seconds": 180,
                        },
                        "split": {
                            "target_column": "views",
                            "collection_date": None,
                            "end_date_offset_days": 30,
                            "tuning_weeks": 8,
                            "final_test_weeks": 8,
                            "unseen_creator_fraction": 0.10,
                            "history_min_lag_days": 7,
                            "usual_window_posts": 10,
                            "metadata_path": str(root / "split_metadata.json"),
                            "forbidden_features": ["channel_subscriber_count"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_path = root / "data_note.md"
            generate_data_note(config_path=cfg_path, output_path=out_path, env_path=root / ".env")
            text = out_path.read_text(encoding="utf-8")

            self.assertIn("`77`", text)
            self.assertIn("Not yet computed", text)
            self.assertIn("not found", text)
            self.assertIn("Missing `.env`", text)
            self.assertIn("`30` days", text)
            self.assertIn("channel_subscriber_count", text)

    def test_populated_artifacts_render_computed_values_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_path = root / "seed.csv"
            seed_path.write_text("channel_id,price_band\nUC1,Low\nUC2,High\n", encoding="utf-8")

            videos_path = root / "videos.csv"
            pd.DataFrame(
                [
                    {
                        "video_id": "v1",
                        "channel_id": "UC1",
                        "publish_date": "2025-01-10T00:00:00Z",
                        "views": 100,
                        "likes": None,
                        "collection_date": "2026-06-01",
                    },
                    {
                        "video_id": "v2",
                        "channel_id": "UC2",
                        "publish_date": "2026-04-20T00:00:00Z",
                        "views": 500,
                        "likes": 20,
                        "collection_date": "2026-06-01",
                    },
                ]
            ).to_csv(videos_path, index=False)

            coll_rep = root / "collection_summary.json"
            coll_rep.write_text(
                json.dumps(
                    {
                        "eligible_channels_count": 0,
                        "price_band_present": True,
                        "count_per_price_band": {"seed_channels": {"High": 1, "Low": 1}},
                        "quota": {"cumulative_quota_used": 6, "session_quota_used": 6, "session_cache_hits": 0},
                    }
                ),
                encoding="utf-8",
            )

            split_meta = root / "split_metadata.json"
            split_meta.write_text(
                json.dumps(
                    {
                        "random_seed": 42,
                        "total_creators": 2,
                        "seen_creators_count": 1,
                        "unseen_creators_count": 1,
                        "unseen_creators": ["UC2"],
                        "dates": {
                            "collection_date": "2026-06-01",
                            "end_date": "2026-05-02",
                            "train_start": "2025-01-10",
                            "train_end": "2026-01-10",
                            "tuning_start": "2026-01-11",
                            "tuning_end": "2026-03-07",
                            "final_test_start": "2026-03-08",
                            "final_test_end": "2026-05-02",
                        },
                        "row_counts_by_split": {"train": 1, "final_test": 1},
                        "final_test_seen_rows": 0,
                        "final_test_unseen_rows": 1,
                    }
                ),
                encoding="utf-8",
            )

            env_path = root / ".env"
            env_path.write_text("YOUTUBE_API_KEY=PLACEHOLDER\n", encoding="utf-8")

            cfg_path = root / "config.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "random_seed": 42,
                        "dates": {"prediction_date": "2026-05-02"},
                        "youtube_collection": {
                            "seed_channels_path": str(seed_path),
                            "output_csv": str(videos_path),
                            "report_json": str(coll_rep),
                            "batch_size": 50,
                            "max_cache_age_days": 30,
                            "min_posts_threshold": 40,
                            "min_span_days": 365,
                            "shorts_strict_max_seconds": 60,
                            "shorts_extended_max_seconds": 180,
                        },
                        "split": {
                            "target_column": "views",
                            "collection_date": "2026-06-01",
                            "end_date_offset_days": 30,
                            "tuning_weeks": 8,
                            "final_test_weeks": 8,
                            "unseen_creator_fraction": 0.10,
                            "history_min_lag_days": 7,
                            "usual_window_posts": 10,
                            "metadata_path": str(split_meta),
                            "forbidden_features": ["channel_subscriber_count"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_path = root / "data_note.md"
            generate_data_note(config_path=cfg_path, output_path=out_path, env_path=env_path)
            text = out_path.read_text(encoding="utf-8")

            self.assertIn("(2 unique channel IDs)", text)
            self.assertIn("`2025-01-10` to `2026-04-20`", text)
            self.assertIn("**Total video rows**: `2`", text)
            self.assertIn("`likes`: 1 (50.0%)", text)
            self.assertIn("`final_test_start` | `2026-03-08`", text)
            self.assertIn("  - `UC2`", text)
            self.assertIn("`6` units", text)
            self.assertNotIn("PLACEHOLDER", text)  # never leaks .env values


if __name__ == "__main__":
    unittest.main()
