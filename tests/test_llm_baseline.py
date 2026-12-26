"""Unit tests for src/llm_baseline.py (compatible with unittest and pytest)."""

from __future__ import annotations

import json
import math
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.baselines import prepare_scored_dataset
from src.llm_baseline import (
    LLMBaselineConfig,
    assert_prompt_anonymized,
    build_anonymized_prompt,
    parse_llm_prediction,
    run_llm_baseline,
    sample_posts,
)
from src.split import SplitConfig


class _FakeLLMClient:
    model_name = "fake-test-llm-v0"

    def __init__(self, responses: list[str] | None = None) -> None:
        self.prompts: list[str] = []
        self._responses = responses

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self._responses is not None and len(self.prompts) <= len(self._responses):
            return self._responses[len(self.prompts) - 1]
        return json.dumps({"z_pred": 0.0, "z_low": -0.5, "z_high": 0.5, "rationale": "ok"})


def _make_split_cfg() -> SplitConfig:
    return SplitConfig(
        random_seed=42,
        target_column="views",
        collection_date=date(2026, 12, 26),
        end_date_offset_days=30,
        tuning_weeks=8,
        final_test_weeks=8,
        unseen_creator_fraction=0.10,
        history_min_lag_days=7,
        usual_window_posts=10,
        input_csv=pd.io.common.Path("videos.csv") if hasattr(pd.io.common, "Path") else __import__("pathlib").Path("videos.csv"),
        metadata_path=__import__("pathlib").Path("split_metadata.json"),
        forbidden_features=("channel_subscriber_count", "subscriber_count", "subscribers", "subs"),
    )


def _make_llm_cfg(**overrides) -> LLMBaselineConfig:
    from pathlib import Path

    defaults = dict(
        random_seed=42,
        model_name="fake-test-llm-v0",
        api_base_url="http://localhost",
        timeout_seconds=10,
        temperature=0.0,
        tuning_sample_size=200,
        final_test_seen_sample_size=100,
        final_test_unseen_sample_size=100,
        history_results_count=10,
        output_tuning_json=Path("llm_tuning.json"),
        output_final_json=Path("llm_final.json"),
    )
    defaults.update(overrides)
    return LLMBaselineConfig(**defaults)


def _build_panel(n_creators: int = 20, n_posts: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    start = date(2026, 1, 20)
    rows = []
    for c in range(n_creators):
        cid = f"UC_CHAN_{c:02d}"
        cname = f"AwesomeCreator{c:02d}"
        for p in range(n_posts):
            pub = start + timedelta(days=p * 10)
            views = max(0, int(round(1000 * math.exp(float(rng.normal(0.0, 0.2))))))
            rows.append(
                {
                    "video_id": f"{cid}_v{p:02d}",
                    "channel_id": cid,
                    "channel_title": cname,
                    "title": f"Episode {p} by {cname}",
                    "publish_date": pub.isoformat(),
                    "views": views,
                    "channel_subscriber_count": 777777,
                    "collection_date": "2026-12-26",
                }
            )
    return pd.DataFrame(rows)


class TestAnonymizationAndParsing(unittest.TestCase):
    def test_prompt_excludes_creator_name_id_and_subscribers_and_uses_10_prior(self) -> None:
        df = _build_panel(n_creators=2, n_posts=15)
        target = df[df["video_id"] == "UC_CHAN_00_v14"].iloc[0]
        prompt, earlier_10 = build_anonymized_prompt(target, df, min_lag_days=7, history_count=10)

        self.assertEqual(len(earlier_10), 10)
        self.assertNotIn("AwesomeCreator00", prompt)
        self.assertNotIn("UC_CHAN_00", prompt)
        self.assertNotIn("777777", prompt)
        self.assertIn("[REDACTED]", prompt)
        # Ensure all 10 results are >= 7 days before publish_date
        pub_d = pd.to_datetime(target["publish_date"]).date()
        for item in earlier_10:
            self.assertLessEqual(date.fromisoformat(item["date"]), pub_d - timedelta(days=7))

    def test_assert_prompt_anonymized_catches_leak(self) -> None:
        with self.assertRaises(AssertionError):
            assert_prompt_anonymized("Video by AwesomeCreator00", ["AwesomeCreator00"])
        with self.assertRaises(AssertionError):
            assert_prompt_anonymized("This creator has 500 subscribers", [])

    def test_parse_llm_prediction_plain_and_fenced(self) -> None:
        p1 = parse_llm_prediction('{"z_pred": 0.1, "z_low": -0.4, "z_high": 0.6, "rationale": "solid"}')
        self.assertAlmostEqual(p1["z_pred"], 0.1)
        p2 = parse_llm_prediction('Here you go:\n```json\n{"z_pred": 0.0, "z_low": -0.5, "z_high": 0.5}\n```')
        self.assertAlmostEqual(p2["z_high"], 0.5)
        with self.assertRaises(ValueError):
            parse_llm_prediction('{"z_pred": 0.0, "z_low": 0.5, "z_high": -0.5}')


class TestSamplingAndRunner(unittest.TestCase):
    def test_final_test_blocked_without_explicit_switch(self) -> None:
        scored, _ = prepare_scored_dataset(_build_panel(n_creators=20, n_posts=30), _make_split_cfg())
        with self.assertRaises(PermissionError):
            sample_posts(scored, split="final_test", confirm_final=False)

    def test_final_test_samples_100_seen_and_100_unseen_when_allowed(self) -> None:
        # 50 creators * 35 posts ensures plenty of unseen final_test rows (>=100)
        df = _build_panel(n_creators=50, n_posts=35)
        # Push dates so final_test has enough posts per creator
        start = date(2026, 7, 1)
        all_rows = []
        rng = np.random.default_rng(5)
        for c in range(50):
            cid = f"UC_C{c:02d}"
            # 12 early train posts + 25 final_test posts (spaced 2 days apart inside final_test)
            for p in range(12):
                all_rows.append(
                    {
                        "video_id": f"{cid}_t{p}",
                        "channel_id": cid,
                        "channel_title": f"Name{c}",
                        "title": f"Train {p}",
                        "publish_date": (start - timedelta(days=(20 - p) * 10)).isoformat(),
                        "views": int(1000 * math.exp(float(rng.normal(0, 0.2)))),
                        "collection_date": "2026-12-26",
                    }
                )
            for p in range(25):
                all_rows.append(
                    {
                        "video_id": f"{cid}_f{p}",
                        "channel_id": cid,
                        "channel_title": f"Name{c}",
                        "title": f"Final {p}",
                        "publish_date": (date(2026, 10, 2) + timedelta(days=p * 2)).isoformat(),
                        "views": int(1000 * math.exp(float(rng.normal(0, 0.2)))),
                        "collection_date": "2026-12-26",
                    }
                )
        scored, _ = prepare_scored_dataset(pd.DataFrame(all_rows), _make_split_cfg())
        sampled, summary = sample_posts(
            scored,
            split="final_test",
            seed=42,
            final_seen_size=100,
            final_unseen_size=100,
            confirm_final=True,
        )
        self.assertEqual(summary["n_seen"], 100)
        self.assertEqual(summary["n_unseen"], 100)
        self.assertEqual(len(sampled), 200)

    def test_tuning_run_saves_model_prompt_and_answers_and_records_parse_errors(self) -> None:
        scored, _ = prepare_scored_dataset(_build_panel(n_creators=20, n_posts=30), _make_split_cfg())
        client = _FakeLLMClient(
            responses=[
                json.dumps({"z_pred": 0.05, "z_low": -0.3, "z_high": 0.4, "rationale": "steady"}),
                "NOT VALID JSON",
            ]
        )
        cfg = _make_llm_cfg(tuning_sample_size=4)
        report = run_llm_baseline(scored, client, cfg, split="tuning", bootstrap_iterations=200)

        self.assertEqual(report["model_name"], "fake-test-llm-v0")
        self.assertEqual(report["evaluation_split"], "tuning")
        self.assertEqual(report["sample_summary"]["total"], 4)
        self.assertEqual(report["parse_failures"], 1)
        self.assertEqual(len(report["records"]), 4)
        for rec in report["records"]:
            self.assertIn("prompt", rec)
            self.assertIn("raw_response", rec)
            self.assertEqual(len(rec["earlier_10_results"]), 10)
        self.assertEqual(report["metrics"]["n_rows"], 3)


if __name__ == "__main__":
    unittest.main()
