"""Unit tests for src/collect.py (compatible with both unittest and pytest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.collect import (
    CollectionConfig,
    YouTubeCollector,
    build_collection_report,
    estimate_is_short,
    format_report,
    load_seed_channels,
    parse_iso8601_duration,
    purge_expired_cache,
    purge_expired_csv_rows,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    """Fake requests.Session that records calls and returns scripted responses."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, params: dict | None = None, timeout: int = 30) -> _FakeResponse:
        call_params = dict(params or {})
        self.calls.append((url, call_params))
        return self._handler(url, call_params)


def _make_config(tmp_dir: Path, **overrides) -> CollectionConfig:
    defaults = dict(
        seed_channels_path=tmp_dir / "seed_channels.csv",
        raw_cache_dir=tmp_dir / "raw" / "youtube_cache",
        state_path=tmp_dir / "raw" / "youtube_state.json",
        output_csv=tmp_dir / "raw" / "youtube_videos.csv",
        report_json=tmp_dir / "reports" / "collection_summary.json",
        api_base_url="https://www.googleapis.com/youtube/v3",
        batch_size=50,
        max_cache_age_days=30,
        timeout_seconds=10,
        max_quota_per_run=None,
        shorts_strict_max_seconds=60,
        shorts_extended_max_seconds=180,
        min_posts_threshold=40,
        min_span_days=365,
        prediction_date=None,
    )
    defaults.update(overrides)
    return CollectionConfig(**defaults)


class TestHelpers(unittest.TestCase):
    def test_parse_iso8601_duration(self) -> None:
        self.assertEqual(parse_iso8601_duration("PT45S"), 45)
        self.assertEqual(parse_iso8601_duration("PT4M13S"), 253)
        self.assertEqual(parse_iso8601_duration("PT1H2M3S"), 3723)
        self.assertEqual(parse_iso8601_duration("P1DT2H"), 93600)
        self.assertEqual(parse_iso8601_duration("PT0S"), 0)
        self.assertIsNone(parse_iso8601_duration(None))
        self.assertIsNone(parse_iso8601_duration("INVALID"))
        self.assertIsNone(parse_iso8601_duration("PT"))

    def test_estimate_is_short(self) -> None:
        self.assertTrue(estimate_is_short(55, "Regular title"))
        self.assertTrue(estimate_is_short(60, "Boundary"))
        self.assertTrue(estimate_is_short(120, "Quick tip #shorts"))
        self.assertFalse(estimate_is_short(120, "Two minute tutorial"))
        self.assertFalse(estimate_is_short(200, "Too long #shorts"))
        self.assertIsNone(estimate_is_short(None, "Unknown duration #shorts"))

    def test_load_seed_channels_valid_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.csv"
            path.write_text(
                "channelId,price_band\nUC1,Low\nUC2,High\nUC1,Low\n  ,Medium\n",
                encoding="utf-8",
            )
            df = load_seed_channels(path)
            self.assertEqual(df["channel_id"].tolist(), ["UC1", "UC2"])
            self.assertEqual(df["price_band"].tolist(), ["Low", "High"])

    def test_load_seed_channels_missing_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_seed_channels(Path(tmp) / "missing.csv")

    def test_load_seed_channels_missing_id_col_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("name,price_band\nAlice,Low\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_seed_channels(path)


class TestRetention(unittest.TestCase):
    def test_purge_expired_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir()
            now = datetime(2026, 6, 15, tzinfo=timezone.utc)
            old_file = cache_dir / "channels_old.json"
            fresh_file = cache_dir / "channels_fresh.json"
            old_file.write_text(
                json.dumps({"fetched_at": (now - timedelta(days=31)).isoformat(), "payload": {}}),
                encoding="utf-8",
            )
            fresh_file.write_text(
                json.dumps({"fetched_at": (now - timedelta(days=10)).isoformat(), "payload": {}}),
                encoding="utf-8",
            )
            deleted = purge_expired_cache(cache_dir, max_age_days=30, now=now)
            self.assertEqual(deleted, 1)
            self.assertFalse(old_file.exists())
            self.assertTrue(fresh_file.exists())

    def test_purge_expired_csv_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "videos.csv"
            now = datetime(2026, 6, 15, tzinfo=timezone.utc)
            pd.DataFrame(
                [
                    {"video_id": "v_old", "collection_date": "2026-05-01"},
                    {"video_id": "v_new", "collection_date": "2026-06-10"},
                ]
            ).to_csv(csv_path, index=False)
            removed = purge_expired_csv_rows(csv_path, max_age_days=30, now=now)
            self.assertEqual(removed, 1)
            remaining = pd.read_csv(csv_path)
            self.assertEqual(remaining["video_id"].tolist(), ["v_new"])


class TestCollector(unittest.TestCase):
    def test_batches_of_50_pagination_cache_and_no_key_in_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _make_config(tmp_path)
            video_ids = [f"v{i:03d}" for i in range(120)]
            page1 = video_ids[:50]
            page2 = video_ids[50:100]
            page3 = video_ids[100:]

            def handler(url: str, params: dict) -> _FakeResponse:
                if url.endswith("/channels"):
                    return _FakeResponse(
                        200,
                        {
                            "items": [
                                {
                                    "id": "UC1",
                                    "snippet": {"title": "Chan 1"},
                                    "statistics": {"subscriberCount": "10000", "hiddenSubscriberCount": False},
                                    "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}},
                                }
                            ]
                        },
                    )
                if url.endswith("/playlistItems"):
                    tok = params.get("pageToken")
                    if tok is None:
                        return _FakeResponse(
                            200,
                            {
                                "items": [{"contentDetails": {"videoId": v}} for v in page1],
                                "nextPageToken": "P2",
                            },
                        )
                    if tok == "P2":
                        return _FakeResponse(
                            200,
                            {
                                "items": [{"contentDetails": {"videoId": v}} for v in page2],
                                "nextPageToken": "P3",
                            },
                        )
                    return _FakeResponse(
                        200,
                        {"items": [{"contentDetails": {"videoId": v}} for v in page3]},
                    )
                if url.endswith("/videos"):
                    ids = params["id"].split(",")
                    self.assertLessEqual(len(ids), 50)
                    items = []
                    for vid in ids:
                        idx = int(vid[1:])
                        pub = (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=idx * 4)).isoformat()
                        items.append(
                            {
                                "id": vid,
                                "snippet": {"channelId": "UC1", "title": f"Video {vid}", "publishedAt": pub},
                                "statistics": {"viewCount": "500", "likeCount": "25" if idx % 2 == 0 else None},
                                "contentDetails": {"duration": "PT45S" if idx == 0 else "PT5M0S"},
                            }
                        )
                    return _FakeResponse(200, {"items": items})
                raise AssertionError(f"Unexpected URL: {url}")

            fake_key = "SECRET_TEST_KEY_DO_NOT_CACHE"
            session = _FakeSession(handler)
            seed_df = pd.DataFrame([{"channel_id": "UC1", "price_band": "Mid"}])
            collector = YouTubeCollector(cfg, fake_key, session=session, now_fn=lambda: datetime(2026, 6, 15, tzinfo=timezone.utc))

            df, report = collector.collect(seed_df)
            # 1 channels.list + 3 playlistItems.list + 3 videos.list = 7 quota units
            self.assertEqual(report["quota"]["session_quota_used"], 7)
            self.assertEqual(len(df), 120)
            self.assertEqual(report["eligible_channels_count"], 1)
            self.assertEqual(report["missing_values"]["likes"]["missing_count"], 60)

            # Ensure API key is never written into cache files or report
            for cache_file in cfg.raw_cache_dir.glob("*.json"):
                self.assertNotIn(fake_key, cache_file.read_text(encoding="utf-8"))
            self.assertNotIn(fake_key, cfg.report_json.read_text(encoding="utf-8"))

            # Verify videos.list calls were in batches of 50, 50, 20
            video_calls = [p for u, p in session.calls if u.endswith("/videos")]
            self.assertEqual([len(p["id"].split(",")) for p in video_calls], [50, 50, 20])

            # Second run should hit cache completely (0 live calls, 0 quota used)
            session2 = _FakeSession(lambda u, p: (_ for _ in ()).throw(AssertionError("Should hit cache!")))
            collector2 = YouTubeCollector(cfg, fake_key, session=session2, now_fn=lambda: datetime(2026, 6, 16, tzinfo=timezone.utc))
            df2, report2 = collector2.collect(seed_df)
            self.assertEqual(len(df2), 120)
            self.assertEqual(report2["quota"]["session_quota_used"], 0)
            self.assertEqual(report2["quota"]["cumulative_quota_used"], 7)

    def test_resume_after_quota_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _make_config(tmp_path)
            seed_df = pd.DataFrame(
                [
                    {"channel_id": "UC1", "price_band": "Low"},
                    {"channel_id": "UC2", "price_band": "High"},
                ]
            )
            state = {"fail_on_uc2": True}

            def handler(url: str, params: dict) -> _FakeResponse:
                if url.endswith("/channels"):
                    return _FakeResponse(
                        200,
                        {
                            "items": [
                                {
                                    "id": "UC1",
                                    "snippet": {"title": "Chan 1"},
                                    "statistics": {"subscriberCount": "1000"},
                                    "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}},
                                },
                                {
                                    "id": "UC2",
                                    "snippet": {"title": "Chan 2"},
                                    "statistics": {"hiddenSubscriberCount": True},
                                    "contentDetails": {"relatedPlaylists": {"uploads": "UU2"}},
                                },
                            ]
                        },
                    )
                if url.endswith("/playlistItems"):
                    pid = params["playlistId"]
                    if pid == "UU1":
                        return _FakeResponse(200, {"items": [{"contentDetails": {"videoId": "v1"}}]})
                    if state["fail_on_uc2"]:
                        return _FakeResponse(
                            403,
                            {"error": {"errors": [{"reason": "quotaExceeded"}], "message": "Quota exceeded"}},
                        )
                    return _FakeResponse(200, {"items": [{"contentDetails": {"videoId": "v2"}}]})
                if url.endswith("/videos"):
                    vid = params["id"]
                    cid = "UC1" if vid == "v1" else "UC2"
                    return _FakeResponse(
                        200,
                        {
                            "items": [
                                {
                                    "id": vid,
                                    "snippet": {"channelId": cid, "title": vid, "publishedAt": "2026-01-01T00:00:00Z"},
                                    "statistics": {"viewCount": "100", "likeCount": "10"},
                                    "contentDetails": {"duration": "PT2M"},
                                }
                            ]
                        },
                    )
                raise AssertionError(f"Unexpected URL: {url}")

            # First run hits quota error on UC2 after completing UC1
            c1 = YouTubeCollector(cfg, "TEST_KEY", session=_FakeSession(handler))
            df1, rep1 = c1.collect(seed_df)
            self.assertEqual(rep1["quota"]["halted_reason"], "quotaExceeded")
            self.assertEqual(df1["video_id"].tolist(), ["v1"])
            self.assertEqual(rep1["quota"]["session_quota_used"], 3)  # channels + UU1 + v1

            # Resume after quota reset: UC1 served from cache, only UU2 + v2 consume quota
            state["fail_on_uc2"] = False
            c2 = YouTubeCollector(cfg, "TEST_KEY", session=_FakeSession(handler))
            df2, rep2 = c2.collect(seed_df)
            self.assertIsNone(rep2["quota"]["halted_reason"])
            self.assertEqual(sorted(df2["video_id"].tolist()), ["v1", "v2"])
            self.assertEqual(rep2["quota"]["session_quota_used"], 2)  # UU2 + v2
            self.assertEqual(rep2["quota"]["cumulative_quota_used"], 5)
            # Hidden subscriber count on UC2 recorded as missing
            self.assertEqual(rep2["missing_values"]["channel_subscriber_count"]["missing_count"], 1)

    def test_prediction_date_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            from datetime import date

            cfg = _make_config(tmp_path, prediction_date=date(2026, 3, 1))
            seed_df = pd.DataFrame([{"channel_id": "UC1"}])

            def handler(url: str, params: dict) -> _FakeResponse:
                if url.endswith("/channels"):
                    return _FakeResponse(
                        200,
                        {
                            "items": [
                                {
                                    "id": "UC1",
                                    "snippet": {"title": "Chan 1"},
                                    "statistics": {"subscriberCount": "100"},
                                    "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}},
                                }
                            ]
                        },
                    )
                if url.endswith("/playlistItems"):
                    return _FakeResponse(
                        200,
                        {"items": [{"contentDetails": {"videoId": "past"}}, {"contentDetails": {"videoId": "future"}}]},
                    )
                return _FakeResponse(
                    200,
                    {
                        "items": [
                            {
                                "id": "past",
                                "snippet": {"channelId": "UC1", "title": "Past", "publishedAt": "2026-02-28T00:00:00Z"},
                                "statistics": {"viewCount": "10"},
                                "contentDetails": {"duration": "PT3M"},
                            },
                            {
                                "id": "future",
                                "snippet": {"channelId": "UC1", "title": "Future", "publishedAt": "2026-03-02T00:00:00Z"},
                                "statistics": {"viewCount": "999"},
                                "contentDetails": {"duration": "PT3M"},
                            },
                        ]
                    },
                )

            c = YouTubeCollector(cfg, "TEST_KEY", session=_FakeSession(handler))
            df, _ = c.collect(seed_df)
            self.assertEqual(df["video_id"].tolist(), ["past"])

    def test_report_formatting_and_no_price_band(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "video_id": f"v{i}",
                    "channel_id": "UC1",
                    "title": f"T{i}",
                    "publish_date": (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i * 10)).isoformat(),
                    "views": 100,
                    "likes": None,
                    "duration": "PT1M",
                    "duration_seconds": 60,
                    "is_short_estimated": True,
                    "channel_subscriber_count": 500,
                    "collection_date": "2026-06-15",
                }
                for i in range(40)
            ]
        )
        rep = build_collection_report(df, seed_df=pd.DataFrame([{"channel_id": "UC1"}]))
        self.assertEqual(rep["eligible_channels_count"], 1)
        self.assertFalse(rep["price_band_present"])
        text = format_report(rep)
        self.assertIn("price_band column not present", text)
        self.assertIn("likes: 40 (100.0%)", text)


if __name__ == "__main__":
    unittest.main()
