"""Collect YouTube channel and video metadata via the official YouTube Data API v3.

Rules enforced:
- Uses only official YouTube Data API v3 REST endpoints (no scraping).
- Reads channel IDs (and optional price_band) from data/seed_channels.csv.
- Calls channels.list, playlistItems.list (uploads playlist), and videos.list
  in batches of up to 50.
- Caches responses locally under data/raw/youtube_cache/ (git-ignored) and
  enforces a 30-day retention/refresh window.
- Persists state so runs resume cleanly after quota errors and reports quota used.
- Applies config.yaml prediction_date cutoff when configured (no future leakage).
- Reads YOUTUBE_API_KEY strictly from environment / .env (never hardcoded or logged).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd
import requests
import yaml

QUOTA_COSTS: dict[str, int] = {
    "channels": 1,
    "playlistItems": 1,
    "videos": 1,
}

QUOTA_ERROR_REASONS = frozenset(
    {
        "quotaExceeded",
        "dailyLimitExceeded",
        "rateLimitExceeded",
        "userRateLimitExceeded",
    }
)

_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)
_SHORTS_TAG_RE = re.compile(r"(?<!\w)#shorts?\b", re.IGNORECASE)

_CHANNEL_ID_CANDIDATES = ("channel_id", "channelId", "channel", "id")
_PRICE_BAND_CANDIDATES = ("price_band", "priceBand", "band", "tier")


class QuotaExceededError(RuntimeError):
    """Raised when the YouTube Data API quota or configured run cap is reached."""

    def __init__(self, message: str, reason: str = "quotaExceeded") -> None:
        super().__init__(message)
        self.reason = reason


class YouTubeAPIError(RuntimeError):
    """Raised for non-quota YouTube Data API errors."""


@dataclass(frozen=True)
class CollectionConfig:
    seed_channels_path: Path
    raw_cache_dir: Path
    state_path: Path
    output_csv: Path
    report_json: Path
    api_base_url: str
    batch_size: int
    max_cache_age_days: int
    timeout_seconds: int
    max_quota_per_run: int | None
    shorts_strict_max_seconds: int
    shorts_extended_max_seconds: int
    min_posts_threshold: int
    min_span_days: int
    prediction_date: date | None


def load_config(config_path: str | Path = "config.yaml") -> CollectionConfig:
    """Load YouTube collection settings and prediction_date from config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    yc = raw.get("youtube_collection") or {}
    dates = raw.get("dates") or {}
    pred_raw = dates.get("prediction_date")
    pred_date = date.fromisoformat(str(pred_raw)) if pred_raw else None

    batch_size = int(yc.get("batch_size", 50))
    if not (1 <= batch_size <= 50):
        raise ValueError(f"youtube_collection.batch_size must be between 1 and 50, got {batch_size}")

    max_quota_raw = yc.get("max_quota_per_run")
    max_quota = int(max_quota_raw) if max_quota_raw is not None else None

    return CollectionConfig(
        seed_channels_path=Path(yc.get("seed_channels_path", "data/seed_channels.csv")),
        raw_cache_dir=Path(yc.get("raw_cache_dir", "data/raw/youtube_cache")),
        state_path=Path(yc.get("state_path", "data/raw/youtube_state.json")),
        output_csv=Path(yc.get("output_csv", "data/raw/youtube_videos.csv")),
        report_json=Path(yc.get("report_json", "reports/collection_summary.json")),
        api_base_url=str(yc.get("api_base_url", "https://www.googleapis.com/youtube/v3")).rstrip("/"),
        batch_size=batch_size,
        max_cache_age_days=int(yc.get("max_cache_age_days", 30)),
        timeout_seconds=int(yc.get("timeout_seconds", 30)),
        max_quota_per_run=max_quota,
        shorts_strict_max_seconds=int(yc.get("shorts_strict_max_seconds", 60)),
        shorts_extended_max_seconds=int(yc.get("shorts_extended_max_seconds", 180)),
        min_posts_threshold=int(yc.get("min_posts_threshold", 40)),
        min_span_days=int(yc.get("min_span_days", 365)),
        prediction_date=pred_date,
    )


def _load_dotenv_fallback(env_path: Path) -> None:
    """Minimal .env loader when python-dotenv is not installed (never prints values)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_api_key(env_path: str | Path = ".env") -> str:
    """Load YOUTUBE_API_KEY from environment or .env without logging its value."""
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
    except ImportError:
        _load_dotenv_fallback(Path(env_path))

    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing YOUTUBE_API_KEY. Set it in .env (see .env.example) or as an environment variable."
        )
    return api_key


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_iso8601_duration(duration: str | None) -> int | None:
    """Parse an ISO 8601 YouTube duration (e.g. 'PT4M13S') into whole seconds."""
    if not duration or not isinstance(duration, str):
        return None
    match = _DURATION_RE.match(duration.strip())
    if not match:
        return None
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    if duration.strip() in {"P", "PT"}:
        return None
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def estimate_is_short(
    duration_seconds: int | None,
    title: str | None,
    description: str | None = None,
    *,
    strict_max_seconds: int = 60,
    extended_max_seconds: int = 180,
) -> bool | None:
    """Estimate whether a video is a YouTube Short using API-only fields.

    Heuristic (documented because YouTube Data API v3 has no authoritative Shorts flag
    and scraping is disallowed):
    - duration_seconds <= strict_max_seconds (default 60s): True
    - strict_max_seconds < duration_seconds <= extended_max_seconds (default 180s)
      and '#short'/'#shorts' appears in title or description: True
    - otherwise: False
    - missing duration_seconds: None
    """
    if duration_seconds is None:
        return None
    if duration_seconds <= strict_max_seconds:
        return True
    if duration_seconds <= extended_max_seconds:
        text = f"{title or ''}\n{description or ''}"
        return bool(_SHORTS_TAG_RE.search(text))
    return False


def _batched(items: list[str], size: int) -> Iterable[list[str]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def _pick_column(columns: Iterable[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {col.strip(): col for col in columns}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    lower_lookup = {col.strip().lower(): col for col in columns}
    for cand in candidates:
        if cand.lower() in lower_lookup:
            return lower_lookup[cand.lower()]
    return None


def load_seed_channels(csv_path: str | Path) -> pd.DataFrame:
    """Read and deduplicate channel IDs (and optional price_band) from seed_channels.csv."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Seed channels file not found: {path}. Provide channel IDs before collecting."
        )
    df = pd.read_csv(path, dtype=str)
    if df.empty:
        raise ValueError(f"Seed channels file is empty: {path}")

    id_col = _pick_column(df.columns, _CHANNEL_ID_CANDIDATES)
    if id_col is None:
        raise ValueError(
            f"Seed channels file {path} must contain a channel ID column "
            f"(one of {_CHANNEL_ID_CANDIDATES}). Found: {list(df.columns)}"
        )

    band_col = _pick_column(df.columns, _PRICE_BAND_CANDIDATES)
    out = pd.DataFrame({"channel_id": df[id_col].fillna("").astype(str).str.strip()})
    if band_col is not None:
        band_vals = df[band_col].astype("string").str.strip()
        band_vals = band_vals.replace("", pd.NA)
        out["price_band"] = band_vals

    out = out[out["channel_id"] != ""].drop_duplicates(subset=["channel_id"], keep="first")
    if out.empty:
        raise ValueError(f"No valid channel IDs found in {path}")
    return out.reset_index(drop=True)


def _safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_quota_error(status_code: int, payload: dict[str, Any] | None) -> str | None:
    if status_code not in (403, 429):
        return None
    if isinstance(payload, dict):
        err = payload.get("error") or {}
        for item in err.get("errors") or []:
            reason = str(item.get("reason", ""))
            if reason in QUOTA_ERROR_REASONS:
                return reason
        msg = str(err.get("message", "")).lower()
        if "quota" in msg:
            return "quotaExceeded"
    if status_code == 429:
        return "rateLimitExceeded"
    return None


def purge_expired_cache(
    cache_dir: str | Path,
    max_age_days: int = 30,
    *,
    now: datetime | None = None,
) -> int:
    """Delete cached API response files older than max_age_days (30-day retention rule)."""
    root = Path(cache_dir)
    if not root.exists():
        return 0
    ref_now = now or _utc_now()
    cutoff = ref_now - timedelta(days=max_age_days)
    deleted = 0
    for file_path in root.glob("*.json"):
        try:
            entry = json.loads(file_path.read_text(encoding="utf-8"))
            fetched_at = _parse_iso_datetime(entry.get("fetched_at"))
        except (OSError, json.JSONDecodeError):
            fetched_at = None
        if fetched_at is None or fetched_at < cutoff:
            file_path.unlink(missing_ok=True)
            deleted += 1
    return deleted


def purge_expired_csv_rows(
    csv_path: str | Path,
    max_age_days: int = 30,
    *,
    now: datetime | None = None,
) -> int:
    """Drop rows from an existing collected CSV whose collection_date exceeds max_age_days."""
    path = Path(csv_path)
    if not path.exists():
        return 0
    df = pd.read_csv(path)
    if df.empty or "collection_date" not in df.columns:
        return 0
    ref_date = (now or _utc_now()).date()
    cutoff = ref_date - timedelta(days=max_age_days)
    parsed_dates = pd.to_datetime(df["collection_date"], errors="coerce").dt.date
    keep_mask = parsed_dates.notna() & (parsed_dates >= cutoff)
    removed = int((~keep_mask).sum())
    if removed > 0:
        kept = df.loc[keep_mask].copy()
        if kept.empty:
            path.unlink(missing_ok=True)
        else:
            kept.to_csv(path, index=False)
    return removed


class YouTubeCollector:
    """Official YouTube Data API v3 client with caching, 30-day retention, and resume."""

    def __init__(
        self,
        config: CollectionConfig,
        api_key: str,
        *,
        session: requests.Session | None = None,
        now_fn: Callable[[], datetime] = _utc_now,
    ) -> None:
        self.config = config
        self._api_key = api_key
        self._session = session or requests.Session()
        self._now_fn = now_fn

        self.config.raw_cache_dir.mkdir(parents=True, exist_ok=True)
        self.config.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.output_csv.parent.mkdir(parents=True, exist_ok=True)

        self.state = self._load_state()
        self.session_quota_used = 0
        self.session_quota_by_endpoint: dict[str, int] = {}
        self.session_cache_hits = 0
        self.session_live_calls = 0

    def _load_state(self) -> dict[str, Any]:
        if self.config.state_path.exists():
            try:
                data = json.loads(self.config.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("quota_used_total", 0)
                    data.setdefault("quota_used_by_utc_date", {})
                    data.setdefault("quota_used_by_endpoint", {})
                    data.setdefault("completed_channels", [])
                    data.setdefault("pending_page_tokens", {})
                    data.setdefault("halted_reason", None)
                    data.setdefault("last_run_at", None)
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "quota_used_total": 0,
            "quota_used_by_utc_date": {},
            "quota_used_by_endpoint": {},
            "completed_channels": [],
            "pending_page_tokens": {},
            "halted_reason": None,
            "last_run_at": None,
        }

    def _save_state(self) -> None:
        self.state["last_run_at"] = self._now_fn().isoformat()
        self.config.state_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def _cache_file(self, endpoint: str, params: dict[str, Any]) -> Path:
        canonical = json.dumps(
            {"endpoint": endpoint, "params": params},
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return self.config.raw_cache_dir / f"{endpoint}_{digest}.json"

    def _read_cache(self, cache_path: Path) -> dict[str, Any] | None:
        if not cache_path.exists():
            return None
        try:
            entry = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cache_path.unlink(missing_ok=True)
            return None

        fetched_at = _parse_iso_datetime(entry.get("fetched_at"))
        cutoff = self._now_fn() - timedelta(days=self.config.max_cache_age_days)
        if fetched_at is None or fetched_at < cutoff:
            cache_path.unlink(missing_ok=True)
            return None
        return entry

    def _write_cache(self, cache_path: Path, endpoint: str, params: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "endpoint": endpoint,
            "params": params,
            "fetched_at": self._now_fn().isoformat(),
            "quota_cost": QUOTA_COSTS[endpoint],
            "payload": payload,
        }
        cache_path.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        return entry

    def _record_quota(self, endpoint: str, cost: int) -> None:
        utc_day = self._now_fn().date().isoformat()
        self.session_quota_used += cost
        self.session_live_calls += 1
        self.session_quota_by_endpoint[endpoint] = self.session_quota_by_endpoint.get(endpoint, 0) + cost

        self.state["quota_used_total"] = int(self.state.get("quota_used_total", 0)) + cost
        by_day = self.state.setdefault("quota_used_by_utc_date", {})
        by_day[utc_day] = int(by_day.get(utc_day, 0)) + cost
        by_ep = self.state.setdefault("quota_used_by_endpoint", {})
        by_ep[endpoint] = int(by_ep.get(endpoint, 0)) + cost
        self._save_state()

    def api_get(self, endpoint: str, params: dict[str, Any], *, force_refresh: bool = False) -> dict[str, Any]:
        """Call an official YouTube Data API v3 endpoint with caching and quota tracking."""
        if endpoint not in QUOTA_COSTS:
            raise ValueError(f"Unsupported endpoint: {endpoint}")

        clean_params = {k: v for k, v in params.items() if v is not None and k != "key"}
        cache_path = self._cache_file(endpoint, clean_params)

        if not force_refresh:
            cached = self._read_cache(cache_path)
            if cached is not None:
                self.session_cache_hits += 1
                return cached

        cost = QUOTA_COSTS[endpoint]
        if (
            self.config.max_quota_per_run is not None
            and self.session_quota_used + cost > self.config.max_quota_per_run
        ):
            self.state["halted_reason"] = "maxQuotaPerRunReached"
            self._save_state()
            raise QuotaExceededError(
                f"Configured max_quota_per_run ({self.config.max_quota_per_run}) reached "
                f"after {self.session_quota_used} quota units.",
                reason="maxQuotaPerRunReached",
            )

        url = f"{self.config.api_base_url}/{endpoint}"
        request_params = dict(clean_params)
        request_params["key"] = self._api_key

        resp = self._session.get(url, params=request_params, timeout=self.config.timeout_seconds)
        try:
            payload = resp.json()
        except ValueError:
            payload = {}

        if resp.status_code != 200:
            quota_reason = _is_quota_error(resp.status_code, payload)
            if quota_reason:
                self.state["halted_reason"] = quota_reason
                self._save_state()
                raise QuotaExceededError(
                    f"YouTube API quota error ({quota_reason}) on {endpoint} (HTTP {resp.status_code}).",
                    reason=quota_reason,
                )
            err_msg = (
                (payload.get("error") or {}).get("message")
                if isinstance(payload, dict)
                else None
            ) or f"HTTP {resp.status_code}"
            raise YouTubeAPIError(f"YouTube API error on {endpoint}: {err_msg}")

        self._record_quota(endpoint, cost)
        return self._write_cache(cache_path, endpoint, clean_params, payload)

    def fetch_channels(self, channel_ids: list[str], *, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
        """Call channels.list in batches of up to 50."""
        results: dict[str, dict[str, Any]] = {}
        unique_ids = sorted(set(channel_ids))
        for batch in _batched(unique_ids, self.config.batch_size):
            entry = self.api_get(
                "channels",
                {
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(batch),
                    "maxResults": self.config.batch_size,
                },
                force_refresh=force_refresh,
            )
            fetched_date = (_parse_iso_datetime(entry.get("fetched_at")) or self._now_fn()).date().isoformat()
            for item in (entry.get("payload") or {}).get("items") or []:
                cid = item.get("id")
                if not cid:
                    continue
                stats = item.get("statistics") or {}
                hidden_subs = bool(stats.get("hiddenSubscriberCount"))
                subs = None if hidden_subs else _safe_int(stats.get("subscriberCount"))
                uploads_id = (
                    ((item.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads")
                )
                results[cid] = {
                    "channel_id": cid,
                    "channel_title": (item.get("snippet") or {}).get("title"),
                    "uploads_playlist_id": uploads_id,
                    "channel_subscriber_count": subs,
                    "channel_collection_date": fetched_date,
                }
        return results

    def fetch_upload_video_ids(
        self,
        channel_id: str,
        uploads_playlist_id: str,
        *,
        force_refresh: bool = False,
    ) -> list[str]:
        """Paginate playlistItems.list on a channel's uploads playlist, resumable on quota error."""
        video_ids: list[str] = []
        seen: set[str] = set()
        page_token: str | None = None
        visited_tokens: set[str] = set()

        while True:
            if page_token is not None:
                if page_token in visited_tokens:
                    break
                visited_tokens.add(page_token)
            try:
                entry = self.api_get(
                    "playlistItems",
                    {
                        "part": "contentDetails",
                        "playlistId": uploads_playlist_id,
                        "maxResults": self.config.batch_size,
                        "pageToken": page_token,
                    },
                    force_refresh=force_refresh,
                )
            except QuotaExceededError:
                if page_token:
                    self.state["pending_page_tokens"][channel_id] = page_token
                    self._save_state()
                raise

            payload = entry.get("payload") or {}
            for item in payload.get("items") or []:
                vid = (item.get("contentDetails") or {}).get("videoId")
                if vid and vid not in seen:
                    seen.add(vid)
                    video_ids.append(vid)

            next_token = payload.get("nextPageToken")
            if not next_token:
                self.state["pending_page_tokens"].pop(channel_id, None)
                self._save_state()
                break
            page_token = next_token

        return video_ids

    def fetch_videos(self, video_ids: list[str], *, force_refresh: bool = False) -> list[dict[str, Any]]:
        """Call videos.list in batches of up to 50."""
        rows: list[dict[str, Any]] = []
        unique_ids = sorted(set(video_ids))
        for batch in _batched(unique_ids, self.config.batch_size):
            entry = self.api_get(
                "videos",
                {
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(batch),
                    "maxResults": self.config.batch_size,
                },
                force_refresh=force_refresh,
            )
            fetched_date = (_parse_iso_datetime(entry.get("fetched_at")) or self._now_fn()).date().isoformat()
            for item in (entry.get("payload") or {}).get("items") or []:
                vid = item.get("id")
                snippet = item.get("snippet") or {}
                stats = item.get("statistics") or {}
                content = item.get("contentDetails") or {}

                published_at = snippet.get("publishedAt")
                if self.config.prediction_date is not None:
                    pub_dt = _parse_iso_datetime(published_at)
                    if pub_dt is not None and pub_dt.date() > self.config.prediction_date:
                        continue

                duration_raw = content.get("duration")
                duration_sec = parse_iso8601_duration(duration_raw)
                title = snippet.get("title")
                description = snippet.get("description")
                is_short = estimate_is_short(
                    duration_sec,
                    title,
                    description,
                    strict_max_seconds=self.config.shorts_strict_max_seconds,
                    extended_max_seconds=self.config.shorts_extended_max_seconds,
                )

                rows.append(
                    {
                        "video_id": vid,
                        "channel_id": snippet.get("channelId"),
                        "title": title,
                        "publish_date": published_at,
                        "views": _safe_int(stats.get("viewCount")),
                        "likes": _safe_int(stats.get("likeCount")),
                        "duration": duration_raw,
                        "duration_seconds": duration_sec,
                        "is_short_estimated": is_short,
                        "collection_date": fetched_date,
                    }
                )
        return rows

    def collect(
        self,
        seed_df: pd.DataFrame,
        *,
        force_refresh: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Run full collection with caching, 30-day purge, and resume-safe saving."""
        expired_cache_deleted = purge_expired_cache(
            self.config.raw_cache_dir,
            max_age_days=self.config.max_cache_age_days,
            now=self._now_fn(),
        )
        expired_rows_deleted = purge_expired_csv_rows(
            self.config.output_csv,
            max_age_days=self.config.max_cache_age_days,
            now=self._now_fn(),
        )

        # Load any previously collected rows so quota-interrupted runs preserve progress.
        existing_rows: pd.DataFrame
        if self.config.output_csv.exists() and not force_refresh:
            existing_rows = pd.read_csv(self.config.output_csv)
        else:
            existing_rows = pd.DataFrame()

        channel_ids = seed_df["channel_id"].tolist()
        band_map: dict[str, Any] = {}
        if "price_band" in seed_df.columns:
            band_map = dict(zip(seed_df["channel_id"], seed_df["price_band"]))

        halted_reason: str | None = None
        new_rows: list[dict[str, Any]] = []
        completed_set = set(self.state.get("completed_channels", [])) if not force_refresh else set()
        self.state["halted_reason"] = None

        try:
            channels_meta = self.fetch_channels(channel_ids, force_refresh=force_refresh)
            for cid in channel_ids:
                meta = channels_meta.get(cid)
                if not meta or not meta.get("uploads_playlist_id"):
                    continue
                if cid in completed_set and not existing_rows.empty and cid in set(
                    existing_rows.get("channel_id", pd.Series(dtype=str)).astype(str)
                ):
                    continue

                video_ids = self.fetch_upload_video_ids(
                    cid,
                    meta["uploads_playlist_id"],
                    force_refresh=force_refresh,
                )
                video_rows = self.fetch_videos(video_ids, force_refresh=force_refresh)
                for row in video_rows:
                    row["channel_id"] = row["channel_id"] or cid
                    row["channel_subscriber_count"] = meta["channel_subscriber_count"]
                    if "price_band" in seed_df.columns:
                        val = band_map.get(cid)
                        row["price_band"] = None if pd.isna(val) else val
                    new_rows.append(row)

                completed_set.add(cid)
                self.state["completed_channels"] = sorted(completed_set)
                self._save_state()
        except QuotaExceededError as exc:
            halted_reason = exc.reason
            self.state["halted_reason"] = halted_reason
            self._save_state()

        df = self._merge_and_save(existing_rows, new_rows, include_price_band="price_band" in seed_df.columns)
        report = build_collection_report(
            df,
            seed_df=seed_df,
            min_posts=self.config.min_posts_threshold,
            min_span_days=self.config.min_span_days,
            max_cache_age_days=self.config.max_cache_age_days,
            quota_summary={
                "session_quota_used": self.session_quota_used,
                "session_quota_by_endpoint": self.session_quota_by_endpoint,
                "session_live_calls": self.session_live_calls,
                "session_cache_hits": self.session_cache_hits,
                "cumulative_quota_used": self.state.get("quota_used_total", 0),
                "quota_used_by_utc_date": self.state.get("quota_used_by_utc_date", {}),
                "halted_reason": halted_reason,
                "expired_cache_files_deleted": expired_cache_deleted,
                "expired_csv_rows_deleted": expired_rows_deleted,
            },
            now=self._now_fn(),
        )
        self.config.report_json.parent.mkdir(parents=True, exist_ok=True)
        self.config.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return df, report

    def _merge_and_save(
        self,
        existing_rows: pd.DataFrame,
        new_rows: list[dict[str, Any]],
        *,
        include_price_band: bool,
    ) -> pd.DataFrame:
        ordered_cols = [
            "video_id",
            "channel_id",
            "title",
            "publish_date",
            "views",
            "likes",
            "duration",
            "duration_seconds",
            "is_short_estimated",
            "channel_subscriber_count",
            "collection_date",
        ]
        if include_price_band:
            ordered_cols.append("price_band")

        frames = []
        if not existing_rows.empty:
            frames.append(existing_rows)
        if new_rows:
            frames.append(pd.DataFrame(new_rows))

        if not frames:
            df = pd.DataFrame(columns=ordered_cols)
        else:
            df = pd.concat(frames, ignore_index=True)
            if "video_id" in df.columns:
                df = df.drop_duplicates(subset=["video_id"], keep="last")
            for col in ordered_cols:
                if col not in df.columns:
                    df[col] = pd.NA
            df = df[ordered_cols].reset_index(drop=True)

        df.to_csv(self.config.output_csv, index=False)
        return df


def build_collection_report(
    df: pd.DataFrame,
    *,
    seed_df: pd.DataFrame | None = None,
    min_posts: int = 40,
    min_span_days: int = 365,
    max_cache_age_days: int = 30,
    quota_summary: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute eligibility (40+ posts, 12+ months), price-band counts, and missing values."""
    ref_date = (now or _utc_now()).date()

    channel_stats: list[dict[str, Any]] = []
    eligible_channel_ids: set[str] = set()
    if not df.empty and "channel_id" in df.columns:
        pub_dt = pd.to_datetime(df["publish_date"], errors="coerce", utc=True)
        work = df.assign(_pub_dt=pub_dt)
        for cid, group in work.groupby("channel_id", dropna=True):
            post_count = int(len(group))
            valid_dates = group["_pub_dt"].dropna()
            if not valid_dates.empty:
                span_days = int((valid_dates.max() - valid_dates.min()).days)
            else:
                span_days = 0
            eligible = post_count >= min_posts and span_days >= min_span_days
            if eligible:
                eligible_channel_ids.add(str(cid))
            channel_stats.append(
                {
                    "channel_id": str(cid),
                    "post_count": post_count,
                    "span_days": span_days,
                    "eligible": eligible,
                }
            )

    price_band_present = False
    count_per_price_band_seed: dict[str, int] | None = None
    count_per_price_band_collected: dict[str, int] | None = None
    count_per_price_band_eligible: dict[str, int] | None = None

    if seed_df is not None and "price_band" in seed_df.columns:
        price_band_present = True
        seed_bands = seed_df["price_band"].fillna("MISSING").astype(str)
        count_per_price_band_seed = {
            str(k): int(v) for k, v in seed_bands.value_counts().sort_index().items()
        }
        collected_cids = set(df["channel_id"].dropna().astype(str)) if "channel_id" in df.columns else set()
        collected_seed = seed_df[seed_df["channel_id"].astype(str).isin(collected_cids)]
        count_per_price_band_collected = {
            str(k): int(v)
            for k, v in collected_seed["price_band"].fillna("MISSING").astype(str).value_counts().sort_index().items()
        }
        elig_seed = seed_df[seed_df["channel_id"].astype(str).isin(eligible_channel_ids)]
        count_per_price_band_eligible = {
            str(k): int(v)
            for k, v in elig_seed["price_band"].fillna("MISSING").astype(str).value_counts().sort_index().items()
        }
    elif "price_band" in df.columns:
        price_band_present = True
        dedup_ch = df.drop_duplicates(subset=["channel_id"]).copy()
        count_per_price_band_collected = {
            str(k): int(v)
            for k, v in dedup_ch["price_band"].fillna("MISSING").astype(str).value_counts().sort_index().items()
        }
        elig_ch = dedup_ch[dedup_ch["channel_id"].astype(str).isin(eligible_channel_ids)]
        count_per_price_band_eligible = {
            str(k): int(v)
            for k, v in elig_ch["price_band"].fillna("MISSING").astype(str).value_counts().sort_index().items()
        }

    total_rows = int(len(df))
    missing_values: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        pct = round((missing_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        missing_values[col] = {"missing_count": missing_count, "missing_pct": pct}

    oldest_collection_date: str | None = None
    stale_rows_over_retention = 0
    if not df.empty and "collection_date" in df.columns:
        cdates = pd.to_datetime(df["collection_date"], errors="coerce").dt.date.dropna()
        if not cdates.empty:
            oldest_collection_date = cdates.min().isoformat()
            stale_cutoff = ref_date - timedelta(days=max_cache_age_days)
            stale_rows_over_retention = int((cdates < stale_cutoff).sum())

    return {
        "generated_at_utc": (now or _utc_now()).isoformat(),
        "total_seed_channels": int(len(seed_df)) if seed_df is not None else None,
        "total_collected_channels": int(len(channel_stats)),
        "total_videos": total_rows,
        "eligibility_criteria": {
            "min_posts": min_posts,
            "min_span_days": min_span_days,
        },
        "eligible_channels_count": int(len(eligible_channel_ids)),
        "eligible_channel_ids": sorted(eligible_channel_ids),
        "price_band_present": price_band_present,
        "count_per_price_band": {
            "seed_channels": count_per_price_band_seed,
            "collected_channels": count_per_price_band_collected,
            "eligible_channels": count_per_price_band_eligible,
        },
        "missing_values": missing_values,
        "retention": {
            "max_age_days": max_cache_age_days,
            "oldest_collection_date": oldest_collection_date,
            "stale_rows_over_retention": stale_rows_over_retention,
        },
        "quota": quota_summary or {},
    }


def format_report(report: dict[str, Any]) -> str:
    """Format the collection summary report for terminal output."""
    lines = [
        "=== YouTube Collection Report ===",
        f"Seed channels: {report.get('total_seed_channels')}",
        f"Collected channels: {report.get('total_collected_channels')}",
        f"Total videos: {report.get('total_videos')}",
        (
            f"Channels with {report['eligibility_criteria']['min_posts']}+ posts spanning "
            f"{report['eligibility_criteria']['min_span_days']}+ days: "
            f"{report.get('eligible_channels_count')}"
        ),
    ]

    if report.get("price_band_present"):
        lines.append("Count per price band:")
        for scope, counts in (report.get("count_per_price_band") or {}).items():
            if counts is not None:
                lines.append(f"  {scope}: {counts}")
    else:
        lines.append("Count per price band: price_band column not present.")

    lines.append("Missing values:")
    for col, info in (report.get("missing_values") or {}).items():
        lines.append(f"  {col}: {info['missing_count']} ({info['missing_pct']}%)")

    quota = report.get("quota") or {}
    if quota:
        lines.append(
            f"Quota used (session): {quota.get('session_quota_used', 0)} units "
            f"(live calls: {quota.get('session_live_calls', 0)}, "
            f"cache hits: {quota.get('session_cache_hits', 0)}, "
            f"cumulative: {quota.get('cumulative_quota_used', 0)})"
        )
        if quota.get("halted_reason"):
            lines.append(f"Halted early: {quota['halted_reason']} (re-run to resume from cache)")
        if quota.get("expired_cache_files_deleted") or quota.get("expired_csv_rows_deleted"):
            lines.append(
                f"Retention cleanup: deleted {quota.get('expired_cache_files_deleted', 0)} expired cache files, "
                f"{quota.get('expired_csv_rows_deleted', 0)} expired CSV rows."
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect YouTube metadata using the official YouTube Data API v3 only."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--env", default=".env", help="Path to .env file")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore cache and re-fetch live data")
    parser.add_argument(
        "--purge-expired",
        action="store_true",
        help="Delete cached files and CSV rows older than max_cache_age_days (30 days) and exit",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Print summary report from existing output CSV without making API calls",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)

    if args.purge_expired:
        del_files = purge_expired_cache(config.raw_cache_dir, config.max_cache_age_days)
        del_rows = purge_expired_csv_rows(config.output_csv, config.max_cache_age_days)
        print(f"Purged {del_files} expired cache files and {del_rows} expired CSV rows (>{config.max_cache_age_days} days).")
        return 0

    if args.report_only:
        if not config.output_csv.exists():
            print(f"No collected data found at {config.output_csv}.")
            return 1
        df = pd.read_csv(config.output_csv)
        seed_df = load_seed_channels(config.seed_channels_path) if config.seed_channels_path.exists() else None
        report = build_collection_report(
            df,
            seed_df=seed_df,
            min_posts=config.min_posts_threshold,
            min_span_days=config.min_span_days,
            max_cache_age_days=config.max_cache_age_days,
        )
        print(format_report(report))
        return 0

    seed_df = load_seed_channels(config.seed_channels_path)
    api_key = get_api_key(args.env)
    collector = YouTubeCollector(config, api_key)
    _, report = collector.collect(seed_df, force_refresh=args.force_refresh)
    print(format_report(report))
    return 2 if (report.get("quota") or {}).get("halted_reason") else 0


if __name__ == "__main__":
    raise SystemExit(main())
