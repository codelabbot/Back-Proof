"""Unit and leakage tests for src/split.py (compatible with unittest and pytest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.split import (
    SplitConfig,
    assert_no_future_leakage,
    assign_splits,
    build_scoring_table,
    clear_posts_store,
    compute_split_dates,
    compute_usual_views,
    history,
    is_scorable,
    save_split_metadata,
    select_unseen_creators,
    set_posts_store,
    validate_feature_columns,
)


def _make_split_config(tmp_path: Path, **overrides) -> SplitConfig:
    defaults = dict(
        random_seed=42,
        target_column="views",
        collection_date=date(2026, 12, 26),
        end_date_offset_days=30,
        tuning_weeks=8,
        final_test_weeks=8,
        unseen_creator_fraction=0.10,
        history_min_lag_days=7,
        usual_window_posts=10,
        input_csv=tmp_path / "videos.csv",
        metadata_path=tmp_path / "split_metadata.json",
        forbidden_features=("channel_subscriber_count", "subscriber_count", "subscribers", "subs"),
    )
    defaults.update(overrides)
    return SplitConfig(**defaults)


def _make_creator_posts(
    creator: str,
    dates: list[str],
    views: list[int | None],
    *,
    subscriber_count: int = 999999,
) -> list[dict]:
    return [
        {
            "video_id": f"{creator}_v{i:03d}",
            "channel_id": creator,
            "publish_date": d,
            "views": v,
            "channel_subscriber_count": subscriber_count,
            "collection_date": "2026-12-26",
        }
        for i, (d, v) in enumerate(zip(dates, views))
    ]


class TestSplitDatesAndHoldout(unittest.TestCase):
    def test_exact_date_boundaries_no_gaps_no_overlaps(self) -> None:
        collection_date = date(2026, 12, 26)
        dates = compute_split_dates(collection_date)

        # end = collection date minus 30 days
        self.assertEqual(dates["end_date"], date(2026, 11, 26))
        self.assertEqual(dates["final_test_end"], dates["end_date"])

        # Exact 8-week (56-day) windows
        final_len = (dates["final_test_end"] - dates["final_test_start"]).days + 1
        tuning_len = (dates["tuning_end"] - dates["tuning_start"]).days + 1
        self.assertEqual(final_len, 56)
        self.assertEqual(tuning_len, 56)

        # Gap-free, non-overlapping boundaries
        self.assertEqual(dates["tuning_end"] + timedelta(days=1), dates["final_test_start"])
        self.assertEqual(dates["train_end"] + timedelta(days=1), dates["tuning_start"])

    def test_unseen_creator_holdout_deterministic_and_row_order_invariant(self) -> None:
        creators = [f"UC{i:02d}" for i in range(20)]
        h1 = select_unseen_creators(creators, seed=42, fraction=0.10)
        h2 = select_unseen_creators(list(reversed(creators)), seed=42, fraction=0.10)
        h3 = select_unseen_creators(creators, seed=99, fraction=0.10)

        self.assertEqual(len(h1), 2)
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_assign_splits_excludes_unseen_from_train_and_tuning_and_excludes_after_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _make_split_config(tmp_path)
            dates = compute_split_dates(cfg.collection_date)

            rows = []
            for i in range(20):
                cid = f"UC{i:02d}"
                rows.extend(
                    _make_creator_posts(
                        cid,
                        [
                            dates["train_end"].isoformat(),
                            dates["tuning_start"].isoformat(),
                            dates["tuning_end"].isoformat(),
                            dates["final_test_start"].isoformat(),
                            dates["final_test_end"].isoformat(),
                            (dates["end_date"] + timedelta(days=1)).isoformat(),
                        ],
                        [100, 200, 300, 400, 500, 600],
                    )
                )
            df = pd.DataFrame(rows)
            split_df, meta = assign_splits(df, cfg)

            unseen = set(meta["unseen_creators"])
            self.assertEqual(len(unseen), 2)

            # Unseen creators must NEVER appear in train or tuning
            train_and_tuning = split_df[split_df["split"].isin(["train", "tuning"])]
            self.assertTrue(train_and_tuning["channel_id"].isin(unseen).sum() == 0)

            # Unseen creators DO appear in final_test with flag set
            ft_unseen = split_df[(split_df["split"] == "final_test") & (split_df["is_unseen_creator"])]
            self.assertEqual(len(ft_unseen), 2 * 2)  # 2 unseen creators * 2 final_test posts

            # Posts after end (collection_date - 30d) must never appear in any active split
            after_end = split_df[pd.to_datetime(split_df["publish_date"]).dt.date > dates["end_date"]]
            self.assertTrue((after_end["split"] == "excluded_after_end").all())

            # Metadata persistence check
            saved = save_split_metadata(meta, cfg.metadata_path)
            loaded = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(loaded["random_seed"], 42)
            self.assertEqual(loaded["target_column"], "views")
            self.assertEqual(loaded["unseen_creators"], sorted(unseen))
            self.assertEqual(loaded["dates"]["end_date"], dates["end_date"].isoformat())

    def test_multiple_collection_dates_rejected_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_split_config(Path(tmp), collection_date=None)
            df = pd.DataFrame(
                [
                    {"channel_id": "UC1", "publish_date": "2026-01-01", "views": 10, "collection_date": "2026-12-25"},
                    {"channel_id": "UC2", "publish_date": "2026-01-01", "views": 10, "collection_date": "2026-12-26"},
                ]
            )
            with self.assertRaises(ValueError):
                assign_splits(df, cfg)


class TestLeakagePrevention(unittest.TestCase):
    def tearDown(self) -> None:
        clear_posts_store()

    def test_history_enforces_strict_7_day_lag_on_dates(self) -> None:
        pred = date(2026, 6, 15)
        rows = _make_creator_posts(
            "UC1",
            [
                "2026-06-07",  # -8 days: allowed
                "2026-06-08",  # -7 days: allowed (exact boundary)
                "2026-06-09",  # -6 days: MUST EXCLUDE
                "2026-06-14",  # -1 day:  MUST EXCLUDE
                "2026-06-15",  # same day: MUST EXCLUDE
                "2026-06-16",  # future:  MUST EXCLUDE
                "2026-09-01",  # far future: MUST EXCLUDE
            ],
            [10, 20, 30, 40, 50, 60, 70],
        )
        df = pd.DataFrame(rows)
        hist = history("UC1", pred, posts_df=df)
        self.assertEqual(hist["publish_date"].tolist(), ["2026-06-07", "2026-06-08"])
        assert_no_future_leakage("UC1", pred, hist)

    def test_history_enforces_exact_datetime_lag(self) -> None:
        pred = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        rows = _make_creator_posts(
            "UC1",
            [
                "2026-06-08T12:00:00Z",  # exactly 7d 0h before: allowed
                "2026-06-08T12:00:01Z",  # 6d 23h 59m 59s before: MUST EXCLUDE
            ],
            [100, 9999],
        )
        df = pd.DataFrame(rows)
        hist = history("UC1", pred, posts_df=df)
        self.assertEqual(hist["views"].tolist(), [100])
        assert_no_future_leakage("UC1", pred, hist)

    def test_future_data_mutation_does_not_change_history_or_usual(self) -> None:
        pred = date(2026, 6, 15)
        past_dates = [(pred - timedelta(days=20 - i)).isoformat() for i in range(12)]  # -20 .. -9
        past_views = [100 + i * 10 for i in range(12)]
        recent_and_future = [
            (pred - timedelta(days=6)).isoformat(),
            pred.isoformat(),
            (pred + timedelta(days=30)).isoformat(),
        ]
        df_a = pd.DataFrame(
            _make_creator_posts("UC1", past_dates + recent_and_future, past_views + [1, 2, 3])
        )
        df_b = pd.DataFrame(
            _make_creator_posts("UC1", past_dates + recent_and_future, past_views + [999999, 888888, 777777])
        )

        hist_a = history("UC1", pred, posts_df=df_a)
        hist_b = history("UC1", pred, posts_df=df_b)
        pd.testing.assert_frame_equal(hist_a, hist_b)
        self.assertEqual(
            compute_usual_views("UC1", pred, posts_df=df_a),
            compute_usual_views("UC1", pred, posts_df=df_b),
        )

    def test_no_cross_creator_leakage(self) -> None:
        pred = date(2026, 6, 15)
        rows = _make_creator_posts("UC1", ["2026-05-01"], [100]) + _make_creator_posts(
            "UC2", ["2026-05-01"], [9999]
        )
        df = pd.DataFrame(rows)
        hist = history("UC1", pred, posts_df=df)
        self.assertEqual(hist["channel_id"].tolist(), ["UC1"])
        assert_no_future_leakage("UC1", pred, hist)

    def test_usual_requires_10_valid_posts_and_uses_latest_10(self) -> None:
        pred = date(2026, 6, 15)
        # 9 posts -> not scorable
        d9 = [(pred - timedelta(days=30 - i)).isoformat() for i in range(9)]
        df9 = pd.DataFrame(_make_creator_posts("UC1", d9, [100] * 9))
        self.assertIsNone(compute_usual_views("UC1", pred, posts_df=df9))
        self.assertFalse(is_scorable("UC1", pred, posts_df=df9))

        # 12 posts, but 3 missing views -> only 9 valid -> still not scorable
        d12 = [(pred - timedelta(days=30 - i)).isoformat() for i in range(12)]
        v12 = [100] * 9 + [None, None, None]
        df12_nan = pd.DataFrame(_make_creator_posts("UC1", d12, v12))
        self.assertIsNone(compute_usual_views("UC1", pred, posts_df=df12_nan))

        # 15 eligible posts + 1 too-recent post with huge views
        d15 = [(pred - timedelta(days=25 - i)).isoformat() for i in range(15)]  # -25 .. -11
        v15 = [1, 2, 3, 4, 5] + [100, 120, 140, 160, 180, 200, 220, 240, 260, 280]
        df15 = pd.DataFrame(
            _make_creator_posts(
                "UC1",
                d15 + [(pred - timedelta(days=3)).isoformat()],
                v15 + [9999999],
            )
        )
        # Median of latest 10 (100..280 step 20) is (180 + 200) / 2 = 190.0
        self.assertEqual(compute_usual_views("UC1", pred, posts_df=df15), 190.0)
        self.assertTrue(is_scorable("UC1", pred, posts_df=df15))

    def test_subscriber_count_stripped_and_forbidden_as_feature(self) -> None:
        pred = date(2026, 6, 15)
        df = pd.DataFrame(
            _make_creator_posts("UC1", ["2026-05-01"], [500], subscriber_count=123456)
        )
        df["subscriber_count"] = 123456
        df["subscribers"] = 123456

        hist = history("UC1", pred, posts_df=df)
        for col in ("channel_subscriber_count", "subscriber_count", "subscribers"):
            self.assertNotIn(col, hist.columns)

        for bad_name in ("channel_subscriber_count", "Subscriber_Count", "subscribers", "subs"):
            with self.assertRaises(ValueError):
                validate_feature_columns(["views", bad_name])

    def test_two_argument_history_and_defensive_copy(self) -> None:
        pred = date(2026, 6, 15)
        df = pd.DataFrame(_make_creator_posts("UC1", ["2026-05-01"], [500]))
        set_posts_store(df)

        h1 = history("UC1", pred)
        h1.loc[0, "views"] = -999
        h2 = history("UC1", pred)
        self.assertEqual(int(h2.loc[0, "views"]), 500)

    def test_assert_no_future_leakage_catches_bad_rows_and_forbidden_cols(self) -> None:
        pred = date(2026, 6, 15)
        leaking_df = pd.DataFrame(
            [{"channel_id": "UC1", "publish_date": "2026-06-10", "views": 100}]
        )
        with self.assertRaises(AssertionError):
            assert_no_future_leakage("UC1", pred, leaking_df)

        sub_df = pd.DataFrame(
            [{"channel_id": "UC1", "publish_date": "2026-05-01", "channel_subscriber_count": 5000}]
        )
        with self.assertRaises(ValueError):
            assert_no_future_leakage("UC1", pred, sub_df)

        wrong_creator_df = pd.DataFrame(
            [{"channel_id": "UC2", "publish_date": "2026-05-01", "views": 100}]
        )
        with self.assertRaises(AssertionError):
            assert_no_future_leakage("UC1", pred, wrong_creator_df)

    def test_build_scoring_table_uses_history_only(self) -> None:
        base = date(2026, 1, 1)
        # 12 posts spaced 10 days apart -> posts 0..9 have <10 posts >=7d before; posts 10..11 have >=10
        dates = [(base + timedelta(days=i * 10)).isoformat() for i in range(12)]
        views = [100] * 10 + [99999, 88888]
        df = pd.DataFrame(_make_creator_posts("UC1", dates, views))

        scored = build_scoring_table(df)
        self.assertEqual(scored["scorable"].tolist(), [False] * 10 + [True, True])
        self.assertTrue(scored.loc[:9, "usual_views"].isna().all())
        # Post 10 sees posts 0..9 (all 100 views), NOT post 10 or 11
        self.assertEqual(float(scored.loc[10, "usual_views"]), 100.0)
        # Post 11 sees posts 0..10 (10 days gap >= 7), latest 10 are 9x100 + 1x99999 -> median 100.0
        self.assertEqual(float(scored.loc[11, "usual_views"]), 100.0)


if __name__ == "__main__":
    unittest.main()
