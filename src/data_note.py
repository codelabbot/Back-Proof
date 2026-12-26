"""Generate reports/data_note.md strictly from config.yaml and computed artifacts.

Rule 2 compliance:
- Never invents dataset sizes, date ranges, missing counts, split dates, or unseen creators.
- Every numeric value in the generated Markdown is read directly from config.yaml,
  reports/collection_summary.json, reports/split_metadata.json, or data/raw/youtube_videos.csv.
- Missing artifacts are reported explicitly as not yet computed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def _compute_csv_stats(csv_path: Path) -> dict[str, Any] | None:
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    pub_min: str | None = None
    pub_max: str | None = None
    if "publish_date" in df.columns and not df.empty:
        pub_dt = pd.to_datetime(df["publish_date"], errors="coerce", utc=True).dropna()
        if not pub_dt.empty:
            pub_min = pub_dt.min().date().isoformat()
            pub_max = pub_dt.max().date().isoformat()

    collection_dates: list[str] = []
    if "collection_date" in df.columns and not df.empty:
        cd = pd.to_datetime(df["collection_date"], errors="coerce").dt.date.dropna().unique()
        collection_dates = sorted(d.isoformat() for d in cd)

    unique_channels = (
        int(df["channel_id"].dropna().nunique()) if "channel_id" in df.columns else None
    )
    missing_counts = {
        str(col): {
            "count": int(df[col].isna().sum()),
            "pct": round(float(df[col].isna().mean() * 100.0), 2) if len(df) > 0 else 0.0,
        }
        for col in df.columns
    }
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "unique_channels": unique_channels,
        "publish_date_min": pub_min,
        "publish_date_max": pub_max,
        "collection_dates": collection_dates,
        "missing_values": missing_counts,
    }


def _count_seed_channels(seed_path: Path) -> int | None:
    if not seed_path.exists():
        return None
    df = pd.read_csv(seed_path, dtype=str)
    for col in ("channel_id", "channelId", "channel", "id"):
        if col in df.columns:
            vals = df[col].fillna("").astype(str).str.strip()
            return int(vals[vals != ""].nunique())
    return None


def build_data_note_markdown(
    *,
    config: dict[str, Any],
    seed_path: Path,
    csv_stats: dict[str, Any] | None,
    collection_report: dict[str, Any] | None,
    split_metadata: dict[str, Any] | None,
    seed_channel_count: int | None,
    dotenv_exists: bool,
    source_paths: dict[str, str],
) -> str:
    """Render reports/data_note.md using only code-computed values."""
    yc = config.get("youtube_collection") or {}
    sp = config.get("split") or {}
    cfg_dates = config.get("dates") or {}

    random_seed = config.get("random_seed")
    retention_days = yc.get("max_cache_age_days")
    batch_size = yc.get("batch_size")
    min_posts = yc.get("min_posts_threshold")
    min_span_days = yc.get("min_span_days")
    shorts_strict = yc.get("shorts_strict_max_seconds")
    shorts_ext = yc.get("shorts_extended_max_seconds")

    end_offset = sp.get("end_date_offset_days")
    tuning_weeks = sp.get("tuning_weeks")
    final_weeks = sp.get("final_test_weeks")
    holdout_frac = sp.get("unseen_creator_fraction")
    lag_days = sp.get("history_min_lag_days")
    usual_window = sp.get("usual_window_posts")
    target_col = sp.get("target_column")
    forbidden = sp.get("forbidden_features") or []

    lines: list[str] = [
        "# BackProof — Data Note",
        "",
        "Generated automatically by `src/data_note.py` from `config.yaml` and computed local artifacts. "
        "No numbers, dates, or creator IDs are manually entered.",
        "",
        "## 1. Sources",
        "- **Primary source**: Official YouTube Data API v3 REST endpoints only "
        "(`channels.list`, `playlistItems.list` on uploads playlists, and `videos.list` in batches of up to "
        f"`{batch_size}`). No web scraping is used.",
        f"- **Seed list**: `{source_paths['seed_csv']}` "
        + (
            f"({seed_channel_count} unique channel IDs)."
            if seed_channel_count is not None
            else "(**not found** — not yet provided)."
        ),
        f"- **Collected dataset**: `{source_paths['videos_csv']}` "
        + ("(present)." if csv_stats is not None else "(**not found** — collection has not been run)."),
        f"- **Collection summary**: `{source_paths['collection_report']}` "
        + ("(present)." if collection_report is not None else "(**not found**)."),
        f"- **Split metadata**: `{source_paths['split_metadata']}` "
        + ("(present)." if split_metadata is not None else "(**not found**)."),
        "",
        "## 2. Licence and API Terms",
        "- Access is restricted to the official **YouTube Data API v3**; scraping and unauthorized "
        "extraction are prohibited by project code.",
        f"- **Retention / refresh**: Raw API responses and collected rows are configured to be purged "
        f"or refreshed within **`{retention_days}` days** (`youtube_collection.max_cache_age_days` in `config.yaml`).",
        "- **Storage / VCS hygiene**: Raw API cache, state, and collected CSV/Parquet files are "
        "excluded from git via `.gitignore` (`data/raw/`).",
        "- **Credentials**: `YOUTUBE_API_KEY` is loaded only from `.env` or environment variables "
        "(never written to cache files, reports, or git).",
        "- Verify the current YouTube API Services Terms of Service and Developer Policies directly "
        "on Google Developers before redistribution or deployment.",
        "",
        "## 3. Date Range",
    ]

    if csv_stats is not None and csv_stats["publish_date_min"] is not None:
        lines.append(
            f"- **Published video dates**: `{csv_stats['publish_date_min']}` to `{csv_stats['publish_date_max']}` (UTC)."
        )
        lines.append(
            f"- **Collection date(s)**: `{', '.join(csv_stats['collection_dates']) or 'none'}`."
        )
    else:
        lines.append("- **Published video dates**: Not yet computed (no collected video CSV found).")
        lines.append("- **Collection date(s)**: Not yet computed (no collected video CSV found).")
    lines.append(f"- **Configured `dates.prediction_date`**: `{cfg_dates.get('prediction_date')}`.")
    lines.append(f"- **Configured `split.collection_date`**: `{sp.get('collection_date')}`.")

    lines.extend(["", "## 4. Size"])
    if csv_stats is not None:
        lines.append(f"- **Total video rows**: `{csv_stats['rows']}`")
        lines.append(f"- **Unique channels**: `{csv_stats['unique_channels']}`")
        lines.append(f"- **Columns ({len(csv_stats['columns'])})**: `{', '.join(csv_stats['columns'])}`")
    else:
        lines.append("- **Total video rows**: Not yet computed (no collected video CSV found).")
        lines.append("- **Unique channels**: Not yet computed (no collected video CSV found).")

    if collection_report is not None:
        lines.append(
            f"- **Eligible channels ({min_posts}+ posts spanning {min_span_days}+ days)**: "
            f"`{collection_report.get('eligible_channels_count')}`"
        )
        if collection_report.get("price_band_present"):
            lines.append(
                f"- **Count per price band**: `{json.dumps(collection_report.get('count_per_price_band'))}`"
            )
        else:
            lines.append("- **Count per price band**: `price_band` column not present in seed/collected data.")
        quota = collection_report.get("quota") or {}
        if quota:
            lines.append(
                f"- **Quota logged (cumulative)**: `{quota.get('cumulative_quota_used', 0)}` units "
                f"(last session: `{quota.get('session_quota_used', 0)}` units, "
                f"cache hits: `{quota.get('session_cache_hits', 0)}`)."
            )
    else:
        lines.append(
            f"- **Eligible channels ({min_posts}+ posts spanning {min_span_days}+ days)**: "
            "Not yet computed (`reports/collection_summary.json` not found)."
        )
        lines.append("- **Count per price band**: Not yet computed.")

    lines.extend(["", "## 5. Known Gaps and Limitations"])
    gaps: list[str] = []
    if seed_channel_count is None:
        gaps.append(f"Missing `{source_paths['seed_csv']}`: seed channel list has not been supplied yet.")
    if not dotenv_exists:
        gaps.append("Missing `.env`: `YOUTUBE_API_KEY` is not configured locally.")
    if csv_stats is None:
        gaps.append(f"Missing `{source_paths['videos_csv']}`: no live YouTube API collection has been run yet.")
    if split_metadata is None:
        gaps.append(f"Missing `{source_paths['split_metadata']}`: temporal split and unseen creator list are not yet generated.")
    if collection_report is not None and not collection_report.get("price_band_present"):
        gaps.append("`price_band` column is absent from the seed/collected dataset.")
    if csv_stats is not None:
        missing_with_na = {
            k: v for k, v in csv_stats["missing_values"].items() if v["count"] > 0
        }
        if missing_with_na:
            formatted = ", ".join(
                f"`{col}`: {info['count']} ({info['pct']}%)" for col, info in missing_with_na.items()
            )
            gaps.append(f"Missing values observed in collected CSV: {formatted}.")
    # Structural / API limitations always true for this design
    gaps.append(
        "YouTube Data API v3 provides no authoritative Shorts flag; `is_short_estimated` is a "
        f"duration/tag heuristic (`<= {shorts_strict}s`, or `<= {shorts_ext}s` with `#short`/`#shorts`)."
    )
    gaps.append(
        "Creators may disable public like counts or subscriber counts; hidden values are recorded as missing."
    )
    gaps.append(
        f"Single-snapshot collection causes newer posts to have immature view counts; posts within "
        f"`{end_offset}` days of `collection_date` are excluded from evaluation splits."
    )
    gaps.append(
        f"Forbidden model features (excluded by `src/split.py`): `{', '.join(forbidden)}`."
    )
    for gap in gaps:
        lines.append(f"- {gap}")

    lines.extend(["", "## 6. Split Dates and Policy"])
    lines.append(f"- **Target measure**: `{target_col}`")
    lines.append(
        f"- **Configured policy (`config.yaml`)**: `end = collection_date - {end_offset} days`; "
        f"`final_test` = last `{final_weeks}` weeks before `end`; "
        f"`tuning` = preceding `{tuning_weeks}` weeks; `train` = earlier posts; "
        f"unseen creator holdout = `{holdout_frac}` (excluded from `train` and `tuning`); "
        f"`history()` lag = `>= {lag_days}` days; `usual` = median of latest `{usual_window}` eligible posts."
    )
    if split_metadata is not None:
        s_dates = split_metadata.get("dates") or {}
        lines.append("")
        lines.append("| Boundary | Date (ISO 8601) |")
        lines.append("| --- | --- |")
        for key in (
            "collection_date",
            "end_date",
            "train_start",
            "train_end",
            "tuning_start",
            "tuning_end",
            "final_test_start",
            "final_test_end",
        ):
            lines.append(f"| `{key}` | `{s_dates.get(key)}` |")
        row_counts = split_metadata.get("row_counts_by_split") or {}
        if row_counts:
            lines.append("")
            lines.append(f"- **Row counts by split**: `{json.dumps(row_counts)}`")
            lines.append(
                f"- **Final test rows (seen / unseen)**: "
                f"`{split_metadata.get('final_test_seen_rows')}` / `{split_metadata.get('final_test_unseen_rows')}`"
            )
    else:
        lines.append("- **Computed split dates**: Not yet computed (`reports/split_metadata.json` not found).")

    lines.extend(["", "## 7. Random Seed"])
    if split_metadata is not None and split_metadata.get("random_seed") is not None:
        lines.append(f"- **Seed used for split (`split_metadata.json`)**: `{split_metadata['random_seed']}`")
    lines.append(f"- **Configured `random_seed` (`config.yaml`)**: `{random_seed}`")

    lines.extend(["", "## 8. Unseen Creator List"])
    if split_metadata is not None and "unseen_creators" in split_metadata:
        unseen = split_metadata.get("unseen_creators") or []
        lines.append(
            f"- **Total creators**: `{split_metadata.get('total_creators')}` "
            f"(seen: `{split_metadata.get('seen_creators_count')}`, "
            f"unseen: `{split_metadata.get('unseen_creators_count')}`)"
        )
        if unseen:
            for cid in unseen:
                lines.append(f"  - `{cid}`")
        else:
            lines.append("- _Empty unseen creator list._")
    else:
        lines.append(
            "- **Unseen creators**: Not yet computed (`reports/split_metadata.json` not found)."
        )

    lines.append("")
    return "\n".join(lines)


def generate_data_note(
    *,
    config_path: str | Path = "config.yaml",
    output_path: str | Path = "reports/data_note.md",
    env_path: str | Path = ".env",
) -> Path:
    """Compute all facts from disk artifacts and write reports/data_note.md."""
    cfg_path = Path(config_path)
    config = _read_yaml(cfg_path)
    yc = config.get("youtube_collection") or {}
    sp = config.get("split") or {}

    seed_path = Path(yc.get("seed_channels_path", "data/seed_channels.csv"))
    videos_csv = Path(yc.get("output_csv", "data/raw/youtube_videos.csv"))
    collection_report_path = Path(yc.get("report_json", "reports/collection_summary.json"))
    split_metadata_path = Path(sp.get("metadata_path", "reports/split_metadata.json"))

    csv_stats = _compute_csv_stats(videos_csv)
    collection_report = _read_json_optional(collection_report_path)
    split_metadata = _read_json_optional(split_metadata_path)
    seed_count = _count_seed_channels(seed_path)

    content = build_data_note_markdown(
        config=config,
        seed_path=seed_path,
        csv_stats=csv_stats,
        collection_report=collection_report,
        split_metadata=split_metadata,
        seed_channel_count=seed_count,
        dotenv_exists=Path(env_path).exists(),
        source_paths={
            "seed_csv": seed_path.as_posix(),
            "videos_csv": videos_csv.as_posix(),
            "collection_report": collection_report_path.as_posix(),
            "split_metadata": split_metadata_path.as_posix(),
        },
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate reports/data_note.md strictly from computed artifacts."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--output", default="reports/data_note.md", help="Output Markdown path")
    parser.add_argument("--env", default=".env", help="Path to .env file")
    args = parser.parse_args(argv)

    out = generate_data_note(config_path=args.config, output_path=args.output, env_path=args.env)
    print(f"Generated {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
