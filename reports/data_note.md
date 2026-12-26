# BackProof — Data Note

Generated automatically by `src/data_note.py` from `config.yaml` and computed local artifacts. No numbers, dates, or creator IDs are manually entered.

## 1. Sources
- **Primary source**: Official YouTube Data API v3 REST endpoints only (`channels.list`, `playlistItems.list` on uploads playlists, and `videos.list` in batches of up to `50`). No web scraping is used.
- **Seed list**: `data/seed_channels.csv` (**not found** — not yet provided).
- **Collected dataset**: `data/raw/youtube_videos.csv` (**not found** — collection has not been run).
- **Collection summary**: `reports/collection_summary.json` (**not found**).
- **Split metadata**: `reports/split_metadata.json` (**not found**).

## 2. Licence and API Terms
- Access is restricted to the official **YouTube Data API v3**; scraping and unauthorized extraction are prohibited by project code.
- **Retention / refresh**: Raw API responses and collected rows are configured to be purged or refreshed within **`30` days** (`youtube_collection.max_cache_age_days` in `config.yaml`).
- **Storage / VCS hygiene**: Raw API cache, state, and collected CSV/Parquet files are excluded from git via `.gitignore` (`data/raw/`).
- **Credentials**: `YOUTUBE_API_KEY` is loaded only from `.env` or environment variables (never written to cache files, reports, or git).
- Verify the current YouTube API Services Terms of Service and Developer Policies directly on Google Developers before redistribution or deployment.

## 3. Date Range
- **Published video dates**: Not yet computed (no collected video CSV found).
- **Collection date(s)**: Not yet computed (no collected video CSV found).
- **Configured `dates.prediction_date`**: `None`.
- **Configured `split.collection_date`**: `None`.

## 4. Size
- **Total video rows**: Not yet computed (no collected video CSV found).
- **Unique channels**: Not yet computed (no collected video CSV found).
- **Eligible channels (40+ posts spanning 365+ days)**: Not yet computed (`reports/collection_summary.json` not found).
- **Count per price band**: Not yet computed.

## 5. Known Gaps and Limitations
- Missing `data/seed_channels.csv`: seed channel list has not been supplied yet.
- Missing `.env`: `YOUTUBE_API_KEY` is not configured locally.
- Missing `data/raw/youtube_videos.csv`: no live YouTube API collection has been run yet.
- Missing `reports/split_metadata.json`: temporal split and unseen creator list are not yet generated.
- YouTube Data API v3 provides no authoritative Shorts flag; `is_short_estimated` is a duration/tag heuristic (`<= 60s`, or `<= 180s` with `#short`/`#shorts`).
- Creators may disable public like counts or subscriber counts; hidden values are recorded as missing.
- Single-snapshot collection causes newer posts to have immature view counts; posts within `30` days of `collection_date` are excluded from evaluation splits.
- Forbidden model features (excluded by `src/split.py`): `channel_subscriber_count, subscriber_count, subscribers, subs`.

## 6. Split Dates and Policy
- **Target measure**: `views`
- **Configured policy (`config.yaml`)**: `end = collection_date - 30 days`; `final_test` = last `8` weeks before `end`; `tuning` = preceding `8` weeks; `train` = earlier posts; unseen creator holdout = `0.1` (excluded from `train` and `tuning`); `history()` lag = `>= 7` days; `usual` = median of latest `10` eligible posts.
- **Computed split dates**: Not yet computed (`reports/split_metadata.json` not found).

## 7. Random Seed
- **Configured `random_seed` (`config.yaml`)**: `42`

## 8. Unseen Creator List
- **Unseen creators**: Not yet computed (`reports/split_metadata.json` not found).
