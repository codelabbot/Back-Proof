"""Temporal and creator holdout splitting plus leak-free history() access.

Contract:
- Target / result measure: views.
- Assumes all data was collected on one date: end = collection_date - 30 days.
- Final test: last 8 weeks (56 days inclusive) ending on `end`.
- Tuning: the 8 weeks (56 days inclusive) immediately before final test.
- Training: everything earlier than tuning.
- Unseen creator holdout: randomly holds out 10% of creators using config.yaml
  random_seed; unseen creators are excluded from training and tuning.
- Single gateway for all features: history(creator, prediction_date) returns
  only posts by that creator published at least 7 days before prediction_date,
  with subscriber-count columns stripped.
- usual = median views of the latest 10 such posts; only posts with 10 valid
  prior posts are scorable.
- Subscriber count must never be used as a model feature.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml

DEFAULT_FORBIDDEN_FEATURES: tuple[str, ...] = (
    "channel_subscriber_count",
    "subscriber_count",
    "subscribers",
    "subs",
)

_SUBSCRIBER_PATTERN = re.compile(r"(subscriber|subscribers|\bsubs\b)", re.IGNORECASE)

# Module-level backing store for the two-argument history(creator, prediction_date) API.
_BOUND_POSTS_DF: pd.DataFrame | None = None
_BOUND_MIN_LAG_DAYS: int = 7
_BOUND_FORBIDDEN_FEATURES: tuple[str, ...] = DEFAULT_FORBIDDEN_FEATURES


@dataclass(frozen=True)
class SplitConfig:
    random_seed: int
    target_column: str
    collection_date: date | None
    end_date_offset_days: int
    tuning_weeks: int
    final_test_weeks: int
    unseen_creator_fraction: float
    history_min_lag_days: int
    usual_window_posts: int
    input_csv: Path
    metadata_path: Path
    forbidden_features: tuple[str, ...]


def load_split_config(config_path: str | Path = "config.yaml") -> SplitConfig:
    """Load seed, split boundaries, and temporal rules from config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "random_seed" not in raw or raw["random_seed"] is None:
        raise ValueError("config.yaml must define random_seed (Rule 3).")

    sp = raw.get("split") or {}
    yc = raw.get("youtube_collection") or {}
    col_date_raw = sp.get("collection_date")
    col_date = date.fromisoformat(str(col_date_raw)) if col_date_raw else None

    forbidden_raw = sp.get("forbidden_features") or list(DEFAULT_FORBIDDEN_FEATURES)
    forbidden = tuple(str(x).strip() for x in forbidden_raw if str(x).strip())

    fraction = float(sp.get("unseen_creator_fraction", 0.10))
    if not (0.0 < fraction < 1.0):
        raise ValueError(f"unseen_creator_fraction must be between 0 and 1, got {fraction}")

    return SplitConfig(
        random_seed=int(raw["random_seed"]),
        target_column=str(sp.get("target_column", "views")),
        collection_date=col_date,
        end_date_offset_days=int(sp.get("end_date_offset_days", 30)),
        tuning_weeks=int(sp.get("tuning_weeks", 8)),
        final_test_weeks=int(sp.get("final_test_weeks", 8)),
        unseen_creator_fraction=fraction,
        history_min_lag_days=int(sp.get("history_min_lag_days", 7)),
        usual_window_posts=int(sp.get("usual_window_posts", 10)),
        input_csv=Path(yc.get("output_csv", "data/raw/youtube_videos.csv")),
        metadata_path=Path(sp.get("metadata_path", "reports/split_metadata.json")),
        forbidden_features=forbidden,
    )


def _to_utc_datetime(value: date | datetime | str | pd.Timestamp) -> tuple[datetime, bool]:
    """Convert date/datetime/string to UTC datetime.

    Returns (utc_datetime, is_date_only).
    """
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("prediction_date cannot be NaT/null")
        is_date_only = (
            value.hour == 0
            and value.minute == 0
            and value.second == 0
            and value.microsecond == 0
            and value.nanosecond == 0
            and value.tzinfo is None
        )
        dt = value.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc), is_date_only

    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc), False

    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc), True

    if isinstance(value, str):
        text = value.strip()
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            parsed_d = date.fromisoformat(text)
            return datetime(parsed_d.year, parsed_d.month, parsed_d.day, tzinfo=timezone.utc), True
        normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc), False

    raise TypeError(f"Unsupported date/datetime type: {type(value)!r}")


def _parse_publish_dates_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def infer_single_collection_date(df: pd.DataFrame, *, override: date | None = None) -> date:
    """Return the single collection_date from override or dataset (errors if multiple)."""
    if override is not None:
        return override
    if "collection_date" not in df.columns:
        raise ValueError("Dataset lacks collection_date column and config.yaml split.collection_date is null.")
    parsed = pd.to_datetime(df["collection_date"], errors="coerce").dt.date.dropna().unique()
    if len(parsed) == 0:
        raise ValueError("No valid collection_date values found in dataset.")
    if len(parsed) > 1:
        raise ValueError(
            f"Expected a single collection_date across dataset, found {len(parsed)}: {sorted(d.isoformat() for d in parsed)}"
        )
    return parsed[0]


def compute_split_dates(
    collection_date: date,
    *,
    end_date_offset_days: int = 30,
    tuning_weeks: int = 8,
    final_test_weeks: int = 8,
    train_start: date | None = None,
) -> dict[str, date | None]:
    """Compute non-overlapping, gap-free inclusive calendar split boundaries.

    - end = collection_date - end_date_offset_days (default 30)
    - final_test: [end - 55d, end] (exactly 8 weeks / 56 days inclusive)
    - tuning:     [end - 111d, end - 56d] (exactly 8 weeks / 56 days inclusive)
    - train:      [train_start, end - 112d] (everything earlier)
    """
    final_days = final_test_weeks * 7
    tuning_days = tuning_weeks * 7
    end_date = collection_date - timedelta(days=end_date_offset_days)
    final_test_start = end_date - timedelta(days=final_days - 1)
    tuning_end = final_test_start - timedelta(days=1)
    tuning_start = tuning_end - timedelta(days=tuning_days - 1)
    train_end = tuning_start - timedelta(days=1)

    return {
        "collection_date": collection_date,
        "end_date": end_date,
        "train_start": train_start,
        "train_end": train_end,
        "tuning_start": tuning_start,
        "tuning_end": tuning_end,
        "final_test_start": final_test_start,
        "final_test_end": end_date,
    }


def select_unseen_creators(
    creators: Iterable[str],
    *,
    seed: int,
    fraction: float = 0.10,
) -> list[str]:
    """Deterministically sample held-out unseen creators sorted for reproducibility."""
    unique_creators = sorted({str(c) for c in creators if c is not None and str(c).strip() != ""})
    n_total = len(unique_creators)
    if n_total <= 1:
        return []
    n_holdout = max(1, int(round(n_total * fraction)))
    rng = random.Random(seed)
    return sorted(rng.sample(unique_creators, n_holdout))


def is_forbidden_feature(name: str, forbidden_features: Iterable[str] = DEFAULT_FORBIDDEN_FEATURES) -> bool:
    """Return True if a column/feature name represents subscriber count (forbidden)."""
    normalized = str(name).strip().lower()
    forbidden_set = {f.strip().lower() for f in forbidden_features}
    if normalized in forbidden_set:
        return True
    return bool(_SUBSCRIBER_PATTERN.search(normalized))


def validate_feature_columns(
    columns: Iterable[str],
    *,
    forbidden_features: Iterable[str] = DEFAULT_FORBIDDEN_FEATURES,
) -> None:
    """Raise ValueError if any candidate feature column is subscriber count."""
    violations = [col for col in columns if is_forbidden_feature(col, forbidden_features)]
    if violations:
        raise ValueError(
            f"Forbidden subscriber-count feature(s) detected: {violations}. "
            "Subscriber count must never be used as a model feature."
        )


def _strip_forbidden_columns(
    df: pd.DataFrame,
    forbidden_features: Iterable[str] = DEFAULT_FORBIDDEN_FEATURES,
) -> pd.DataFrame:
    cols_to_drop = [col for col in df.columns if is_forbidden_feature(col, forbidden_features)]
    if cols_to_drop:
        return df.drop(columns=cols_to_drop)
    return df


def set_posts_store(
    posts_df: pd.DataFrame,
    *,
    min_lag_days: int = 7,
    forbidden_features: Iterable[str] = DEFAULT_FORBIDDEN_FEATURES,
) -> None:
    """Bind the backing dataset for two-argument history(creator, prediction_date) calls."""
    global _BOUND_POSTS_DF, _BOUND_MIN_LAG_DAYS, _BOUND_FORBIDDEN_FEATURES
    if "channel_id" not in posts_df.columns or "publish_date" not in posts_df.columns:
        raise ValueError("posts_df must contain 'channel_id' and 'publish_date' columns.")
    _BOUND_POSTS_DF = posts_df.copy(deep=True)
    _BOUND_MIN_LAG_DAYS = int(min_lag_days)
    _BOUND_FORBIDDEN_FEATURES = tuple(forbidden_features)


def clear_posts_store() -> None:
    """Clear the module-level posts store."""
    global _BOUND_POSTS_DF
    _BOUND_POSTS_DF = None


def history(
    creator: str,
    prediction_date: date | datetime | str | pd.Timestamp,
    posts_df: pd.DataFrame | None = None,
    *,
    min_lag_days: int | None = None,
    forbidden_features: Iterable[str] | None = None,
    drop_forbidden_columns: bool = True,
) -> pd.DataFrame:
    """Return only posts by `creator` published at least 7 days before `prediction_date`.

    All model features must use this function. Returned rows:
    - Belong strictly to `creator`.
    - Have `publish_date <= prediction_date - min_lag_days` (default 7 days).
      * Date-only `prediction_date`: compares UTC calendar dates.
      * Timestamp `prediction_date`: compares exact UTC timestamps.
    - Exclude subscriber-count columns by default so they cannot leak into features.
    - Are sorted oldest -> newest and returned as an isolated copy.
    """
    source = posts_df if posts_df is not None else _BOUND_POSTS_DF
    if source is None:
        raise RuntimeError(
            "No posts dataset provided. Pass posts_df or call set_posts_store(df) first."
        )
    if "channel_id" not in source.columns or "publish_date" not in source.columns:
        raise ValueError("posts_df must contain 'channel_id' and 'publish_date' columns.")

    lag_days = _BOUND_MIN_LAG_DAYS if min_lag_days is None else int(min_lag_days)
    forbidden = _BOUND_FORBIDDEN_FEATURES if forbidden_features is None else tuple(forbidden_features)

    pred_utc, is_date_only = _to_utc_datetime(prediction_date)
    creator_mask = source["channel_id"].astype(str) == str(creator)
    subset = source.loc[creator_mask].copy()
    if subset.empty:
        return _strip_forbidden_columns(subset, forbidden) if drop_forbidden_columns else subset

    pub_ts = _parse_publish_dates_utc(subset["publish_date"])
    if is_date_only:
        cutoff_date = (pred_utc - timedelta(days=lag_days)).date()
        eligible_mask = pub_ts.notna() & (pub_ts.dt.date <= cutoff_date)
    else:
        cutoff_ts = pred_utc - timedelta(days=lag_days)
        eligible_mask = pub_ts.notna() & (pub_ts <= cutoff_ts)

    subset = subset.loc[eligible_mask].copy()
    subset["_sort_ts"] = pub_ts.loc[eligible_mask]
    sort_cols = ["_sort_ts"]
    if "video_id" in subset.columns:
        sort_cols.append("video_id")
    subset = subset.sort_values(by=sort_cols, ascending=True, kind="mergesort").drop(columns=["_sort_ts"])
    if drop_forbidden_columns:
        subset = _strip_forbidden_columns(subset, forbidden)
    return subset.reset_index(drop=True).copy(deep=True)


def assert_no_future_leakage(
    creator: str,
    prediction_date: date | datetime | str | pd.Timestamp,
    history_df: pd.DataFrame,
    *,
    min_lag_days: int = 7,
    forbidden_features: Iterable[str] = DEFAULT_FORBIDDEN_FEATURES,
) -> None:
    """Raise AssertionError if history_df leaks future posts, other creators, or subscriber count."""
    validate_feature_columns(history_df.columns, forbidden_features=forbidden_features)
    if history_df.empty:
        return

    wrong_creator = history_df[history_df["channel_id"].astype(str) != str(creator)]
    if not wrong_creator.empty:
        raise AssertionError(
            f"Creator leakage detected for {creator}: found {len(wrong_creator)} rows from other creators."
        )

    pred_utc, is_date_only = _to_utc_datetime(prediction_date)
    pub_ts = _parse_publish_dates_utc(history_df["publish_date"])
    if pub_ts.isna().any():
        raise AssertionError("Invalid/missing publish_date found in history output.")

    if is_date_only:
        cutoff_date = (pred_utc - timedelta(days=min_lag_days)).date()
        leaking = pub_ts.dt.date > cutoff_date
    else:
        cutoff_ts = pred_utc - timedelta(days=min_lag_days)
        leaking = pub_ts > cutoff_ts

    if leaking.any():
        latest_bad = pub_ts.loc[leaking].max().isoformat()
        raise AssertionError(
            f"Future leakage detected for {creator} at prediction_date={prediction_date}: "
            f"{int(leaking.sum())} post(s) violate {min_lag_days}-day lag (latest={latest_bad})."
        )


def compute_usual_views(
    creator: str,
    prediction_date: date | datetime | str | pd.Timestamp,
    posts_df: pd.DataFrame | None = None,
    *,
    min_lag_days: int = 7,
    window: int = 10,
    target_col: str = "views",
) -> float | None:
    """Return median views of the latest `window` (10) eligible posts, or None if fewer."""
    hist = history(
        creator,
        prediction_date,
        posts_df=posts_df,
        min_lag_days=min_lag_days,
    )
    if hist.empty or target_col not in hist.columns:
        return None
    valid_views = pd.to_numeric(hist[target_col], errors="coerce").dropna()
    if len(valid_views) < window:
        return None
    return float(valid_views.tail(window).median())


def is_scorable(
    creator: str,
    prediction_date: date | datetime | str | pd.Timestamp,
    posts_df: pd.DataFrame | None = None,
    *,
    min_lag_days: int = 7,
    window: int = 10,
    target_col: str = "views",
) -> bool:
    """Return True iff the creator has at least `window` (10) eligible prior posts with views."""
    return (
        compute_usual_views(
            creator,
            prediction_date,
            posts_df=posts_df,
            min_lag_days=min_lag_days,
            window=window,
            target_col=target_col,
        )
        is not None
    )


def build_scoring_table(
    df: pd.DataFrame,
    *,
    min_lag_days: int = 7,
    window: int = 10,
    target_col: str = "views",
) -> pd.DataFrame:
    """Annotate each post with history_count, usual_views, and scorable using history() only."""
    if "channel_id" not in df.columns or "publish_date" not in df.columns:
        raise ValueError("df must contain 'channel_id' and 'publish_date' columns.")
    out = df.copy()
    history_counts: list[int] = []
    usual_vals: list[float | None] = []
    scorable_flags: list[bool] = []

    for row in out.itertuples(index=False):
        cid = getattr(row, "channel_id")
        pub = getattr(row, "publish_date")
        hist = history(cid, pub, posts_df=df, min_lag_days=min_lag_days)
        if hist.empty or target_col not in hist.columns:
            history_counts.append(0)
            usual_vals.append(None)
            scorable_flags.append(False)
            continue
        valid_views = pd.to_numeric(hist[target_col], errors="coerce").dropna()
        count = int(len(valid_views))
        history_counts.append(count)
        if count >= window:
            usual_vals.append(float(valid_views.tail(window).median()))
            scorable_flags.append(True)
        else:
            usual_vals.append(None)
            scorable_flags.append(False)

    out["history_count"] = history_counts
    out["usual_views"] = usual_vals
    out["scorable"] = scorable_flags
    return out


def assign_splits(
    df: pd.DataFrame,
    config: SplitConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign temporal splits and unseen-creator holdout flags without data leakage."""
    if "channel_id" not in df.columns or "publish_date" not in df.columns:
        raise ValueError("Dataset must contain 'channel_id' and 'publish_date' columns.")

    collection_date = infer_single_collection_date(df, override=config.collection_date)
    pub_ts = _parse_publish_dates_utc(df["publish_date"])
    valid_pub_dates = pub_ts.dt.date.dropna()
    train_start = valid_pub_dates.min() if not valid_pub_dates.empty else None

    dates = compute_split_dates(
        collection_date,
        end_date_offset_days=config.end_date_offset_days,
        tuning_weeks=config.tuning_weeks,
        final_test_weeks=config.final_test_weeks,
        train_start=train_start,
    )

    unseen_creators = select_unseen_creators(
        df["channel_id"].astype(str).unique(),
        seed=config.random_seed,
        fraction=config.unseen_creator_fraction,
    )
    unseen_set = set(unseen_creators)

    out = df.copy()
    out["is_unseen_creator"] = out["channel_id"].astype(str).isin(unseen_set)

    pub_dates = pub_ts.dt.date
    splits: list[str] = []
    for pub_d, is_unseen in zip(pub_dates, out["is_unseen_creator"]):
        if pd.isna(pub_d):
            splits.append("excluded_missing_date")
        elif pub_d > dates["end_date"]:
            splits.append("excluded_after_end")
        elif pub_d >= dates["final_test_start"]:
            splits.append("final_test")
        elif pub_d >= dates["tuning_start"]:
            splits.append("excluded_unseen_creator" if is_unseen else "tuning")
        else:
            splits.append("excluded_unseen_creator" if is_unseen else "train")

    out["split"] = splits

    all_creators = sorted(df["channel_id"].dropna().astype(str).unique().tolist())
    split_counts = {k: int(v) for k, v in out["split"].value_counts().sort_index().items()}

    metadata: dict[str, Any] = {
        "target_column": config.target_column,
        "random_seed": config.random_seed,
        "unseen_creator_fraction": config.unseen_creator_fraction,
        "history_min_lag_days": config.history_min_lag_days,
        "usual_window_posts": config.usual_window_posts,
        "forbidden_features": list(config.forbidden_features),
        "dates": {
            k: (v.isoformat() if isinstance(v, date) else None)
            for k, v in dates.items()
        },
        "total_creators": len(all_creators),
        "seen_creators_count": len(all_creators) - len(unseen_creators),
        "unseen_creators_count": len(unseen_creators),
        "unseen_creators": unseen_creators,
        "row_counts_by_split": split_counts,
        "final_test_unseen_rows": int(
            ((out["split"] == "final_test") & (out["is_unseen_creator"])).sum()
        ),
        "final_test_seen_rows": int(
            ((out["split"] == "final_test") & (~out["is_unseen_creator"])).sum()
        ),
    }
    return out, metadata


def save_split_metadata(metadata: dict[str, Any], output_path: str | Path) -> Path:
    """Save split dates, random seed, and unseen creator list as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate temporal and unseen-creator split metadata for BackProof."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--input", default=None, help="Override input CSV path")
    parser.add_argument("--output", default=None, help="Override split metadata JSON path")
    args = parser.parse_args(argv)

    config = load_split_config(args.config)
    input_path = Path(args.input) if args.input else config.input_csv
    if not input_path.exists():
        print(f"Input dataset not found: {input_path}. Run data collection first.")
        return 1

    df = pd.read_csv(input_path)
    _, metadata = assign_splits(df, config)
    out_path = save_split_metadata(metadata, args.output or config.metadata_path)
    print(f"Saved split metadata to {out_path}")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
