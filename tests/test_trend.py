"""Unit tests for src/trend.py (compatible with unittest and pytest)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.split import compute_split_dates
from src.trend import (
    TrendConfig,
    assign_topics,
    backtest_trends_on_tuning,
    build_topic_panel,
    compute_topic_growth,
    discover_and_freeze_topics,
    load_frozen_topics,
)


class _MomentumStubRanker:
    """Deterministic stub ranker that mimics LightGBM interface using momentum."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, group: list[int] | None = None) -> "_MomentumStubRanker":
        assert len(X) == len(y)
        if group is not None:
            assert sum(group) == len(X)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["momentum_4w_ratio"].to_numpy(dtype=float) + 0.01 * X["creator_growth_ratio"].to_numpy(dtype=float)


def _make_trend_cfg(tmp_path: Path, **overrides) -> TrendConfig:
    defaults = dict(
        random_seed=42,
        min_topics=50,
        max_topics=60,
        min_posts_prev_8w=10,
        lookback_weeks=8,
        horizon_weeks=4,
        smoothing_k=5.0,
        top_k=10,
        fastest_fraction=0.20,
        backtest_step_days=7,
        random_draws=200,
        frozen_topics_path=tmp_path / "frozen_topics.json",
        output_json=tmp_path / "trend_backtest_tuning.json",
        lgbm_params={},
    )
    defaults.update(overrides)
    return TrendConfig(**defaults)


def _build_synthetic_trend_data(n_topics: int = 55) -> tuple[pd.DataFrame, dict[str, date | None]]:
    """Build 55 distinct topic keywords with >=10 posts per 8 weeks across train + tuning + final_test."""
    collection_date = date(2026, 12, 26)
    dates = compute_split_dates(collection_date)
    # Cover 12 weeks before tuning_start through final_test_end
    start_d = dates["train_end"] - timedelta(days=110)
    end_d = dates["final_test_end"]
    rows = []
    vid = 0
    cur = start_d
    while cur <= end_d:
        for t in range(n_topics):
            # Vary posting cadence so some topics accelerate while others stay flat
            if (cur - start_d).days % (2 if t % 5 == 0 else 4) == 0:
                cid = f"UC{(vid + t) % 12:02d}"
                rows.append(
                    {
                        "video_id": f"v{vid}",
                        "channel_id": cid,
                        "title": f"Guide to topicword{t:02d} #tag{t:02d}",
                        "publish_date": cur.isoformat(),
                        "views": 1000,
                        "channel_subscriber_count": 50000,
                        "collection_date": collection_date.isoformat(),
                    }
                )
                vid += 1
        cur += timedelta(days=2)
    return pd.DataFrame(rows), dates


class TestTopicDiscoveryAndGrowth(unittest.TestCase):
    def test_freeze_50_plus_topics_and_reject_too_few(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            df, dates = _build_synthetic_trend_data(n_topics=55)
            train_df = df[pd.to_datetime(df["publish_date"]).dt.date <= dates["train_end"]].copy()
            frozen_path = root / "frozen_topics.json"
            topics = discover_and_freeze_topics(train_df, min_topics=50, max_topics=120, output_path=frozen_path)
            self.assertGreaterEqual(len(topics), 50)
            loaded = load_frozen_topics(frozen_path)
            self.assertEqual(topics, loaded)

            # Reject if fewer than 50 topics available
            tiny_df = pd.DataFrame([{"title": "only one topic"}])
            with self.assertRaises(ValueError):
                discover_and_freeze_topics(tiny_df, min_topics=50, strict=True)

    def test_reject_topics_from_tuning_or_final_test_splits(self) -> None:
        bad_df = pd.DataFrame([{"title": "alpha beta", "split": "final_test"}])
        with self.assertRaises(AssertionError):
            discover_and_freeze_topics(bad_df, min_topics=1, strict=False)
        bad_tuning = pd.DataFrame([{"title": "alpha beta", "split": "tuning"}])
        with self.assertRaises(AssertionError):
            discover_and_freeze_topics(bad_tuning, min_topics=1, strict=False)

    def test_smoothed_growth_formula(self) -> None:
        # (15 + 5) / (5 + 5) = 2.0
        self.assertAlmostEqual(compute_topic_growth(15, 5, smoothing_k=5), 2.0)
        # (0 + 5) / (0 + 5) = 1.0
        self.assertAlmostEqual(compute_topic_growth(0, 0, smoothing_k=5), 1.0)


class TestPanelAndLeakage(unittest.TestCase):
    def test_eligibility_requires_10_posts_and_features_ignore_future(self) -> None:
        snap = date(2026, 9, 1)
        topics = [{"topic": "alpha", "kind": "keyword", "term": "alpha"}]
        # 9 posts before snap -> ineligible; 10 posts before snap -> eligible
        past_9 = [snap - timedelta(days=5 * (i + 1)) for i in range(9)]
        df9 = pd.DataFrame(
            [{"channel_id": f"C{i}", "publish_date": d.isoformat(), "title": "alpha"} for i, d in enumerate(past_9)]
        )
        p9, _ = build_topic_panel(assign_topics(df9, topics), [snap], min_posts_prev_8w=10)
        self.assertTrue(p9.empty)

        past_10 = past_9 + [snap - timedelta(days=50)]
        fut_a = [snap + timedelta(days=2)]
        fut_b = [snap + timedelta(days=i) for i in range(1, 20)]

        df_a = pd.DataFrame(
            [{"channel_id": f"C{i}", "publish_date": d.isoformat(), "title": "alpha"} for i, d in enumerate(past_10 + fut_a)]
        )
        df_b = pd.DataFrame(
            [{"channel_id": f"C{i}", "publish_date": d.isoformat(), "title": "alpha"} for i, d in enumerate(past_10 + fut_b)]
        )
        pa, feat_cols = build_topic_panel(assign_topics(df_a, topics), [snap], min_posts_prev_8w=10)
        pb, _ = build_topic_panel(assign_topics(df_b, topics), [snap], min_posts_prev_8w=10)

        self.assertEqual(len(pa), 1)
        pd.testing.assert_frame_equal(pa[feat_cols], pb[feat_cols])
        # Target growth DOES reflect future posts
        self.assertLess(float(pa["growth"].iloc[0]), float(pb["growth"].iloc[0]))
        self.assertFalse(any("subscriber" in c.lower() for c in feat_cols))

    def test_backtest_ignores_final_test_completely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_trend_cfg(root)
            df_a, dates = _build_synthetic_trend_data(n_topics=55)
            df_b = df_a.copy()
            # Corrupt all final_test posts; tuning backtest MUST remain bit-for-bit identical!
            ft_mask = pd.to_datetime(df_b["publish_date"]).dt.date >= dates["final_test_start"]
            df_b.loc[ft_mask, "title"] = "COMPLETELY DIFFERENT FINAL TEST TOPIC"

            _, rep_a = backtest_trends_on_tuning(
                df_a, cfg, dates, ranker_factory=lambda s, p: _MomentumStubRanker()
            )
            _, rep_b = backtest_trends_on_tuning(
                df_b, cfg, dates, ranker_factory=lambda s, p: _MomentumStubRanker()
            )
            self.assertEqual(rep_a["evaluation_split"], "tuning_only")
            self.assertGreaterEqual(rep_a["topic_count"], 50)
            self.assertGreater(rep_a["tuning_snapshot_count"], 0)
            self.assertEqual(rep_a["summary"], rep_b["summary"])
            self.assertEqual(rep_a["per_date"], rep_b["per_date"])
            self.assertIn("last_month_fastest_mean_hits_in_top_20pct", rep_a["summary"])
            self.assertIn("random_expected_mean_hits_in_top_20pct", rep_a["summary"])


if __name__ == "__main__":
    unittest.main()
