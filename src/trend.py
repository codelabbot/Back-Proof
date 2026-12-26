"""Topic discovery, smoothed growth ranking, and tuning backtest for BackProof.

Contract:
- At least 50 topics (hashtags and/or title keywords), discovered strictly on
  `train` posts and frozen to JSON before tuning/final test.
- Eligibility: a topic needs >= 10 posts in the previous 8 weeks ([d-56d, d)).
- Growth formula:
      growth = (posts_next_4w + 5) / (posts_last_4w + 5)
- Features (strictly publish_date < d; never subscriber count):
    * 8 lagged weekly post counts (week_minus_1 .. week_minus_8)
    * totals & momentum (last 4w, prev 4w, momentum_4w_ratio, 1w delta,
      2w ratio, OLS weekly slope, weekly std)
    * distinct creators (4w, prev 4w, 8w, creator_growth_ratio)
- Model: LightGBM ranker (lambdarank, deterministic, lazy import).
- Backtest on tuning dates ONLY (label horizon never crosses into final_test):
    * How many of the top 10 predicted topics fall in the fastest-growing 20%.
    * Compared against last month's fastest growers (`momentum_4w_ratio`)
      and random choice (both exact expectation and seeded draws).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import pandas as pd
import yaml

from src.split import compute_split_dates, load_split_config, validate_feature_columns

_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]{2,40})")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]{2,30}")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "you", "your", "are",
        "was", "were", "have", "has", "had", "not", "but", "all", "can", "will",
        "how", "why", "what", "when", "where", "who", "out", "about", "into",
        "more", "most", "some", "very", "just", "like", "get", "got", "new",
        "best", "top", "full", "part", "ep", "episode", "video", "official",
        "shorts", "short", "day", "days", "week", "month", "year", "one", "two",
        "three", "vs", "feat", "ft", "our", "his", "her", "its", "they", "them",
        "their", "been", "being", "than", "then", "also", "here", "there", "only",
        "make", "made", "know", "really", "actually", "using", "used", "need",
    }
)


class RankerProtocol(Protocol):
    """Minimal ranking model interface (compatible with lightgbm.LGBMRanker)."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, group: list[int] | None = None) -> Any:
        ...

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ...


@dataclass(frozen=True)
class TrendConfig:
    random_seed: int
    min_topics: int
    max_topics: int
    min_posts_prev_8w: int
    lookback_weeks: int
    horizon_weeks: int
    smoothing_k: float
    top_k: int
    fastest_fraction: float
    backtest_step_days: int
    random_draws: int
    frozen_topics_path: Path
    output_json: Path
    lgbm_params: dict[str, Any] = field(default_factory=dict)


def load_trend_config(config_path: str | Path = "config.yaml") -> TrendConfig:
    """Load trend ranking and random_seed settings from config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "random_seed" not in raw or raw["random_seed"] is None:
        raise ValueError("config.yaml must define random_seed (Rule 3).")

    tc = raw.get("trend") or {}
    return TrendConfig(
        random_seed=int(raw["random_seed"]),
        min_topics=int(tc.get("min_topics", 50)),
        max_topics=int(tc.get("max_topics", 100)),
        min_posts_prev_8w=int(tc.get("min_posts_prev_8w", 10)),
        lookback_weeks=int(tc.get("lookback_weeks", 8)),
        horizon_weeks=int(tc.get("horizon_weeks", 4)),
        smoothing_k=float(tc.get("smoothing_k", 5)),
        top_k=int(tc.get("top_k", 10)),
        fastest_fraction=float(tc.get("fastest_fraction", 0.20)),
        backtest_step_days=int(tc.get("backtest_step_days", 7)),
        random_draws=int(tc.get("random_draws", 1000)),
        frozen_topics_path=Path(tc.get("frozen_topics_path", "reports/frozen_topics.json")),
        output_json=Path(tc.get("output_json", "reports/trend_backtest_tuning.json")),
        lgbm_params=dict(tc.get("lgbm_params") or {}),
    )


def default_lgbm_ranker_factory(
    seed: int,
    lgbm_params: dict[str, Any] | None = None,
) -> RankerProtocol:
    """Instantiate a LightGBM lambdarank model lazily."""
    try:
        from lightgbm import LGBMRanker  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "lightgbm is not installed. Install with: python -m pip install lightgbm"
        ) from exc

    params = dict(lgbm_params or {})
    params.update(
        {
            "objective": "lambdarank",
            "random_state": int(seed),
            "deterministic": True,
        }
    )
    return LGBMRanker(**params)


def _extract_title_terms(title: str) -> set[str]:
    if not title:
        return set()
    terms: set[str] = set()
    for tag in _HASHTAG_RE.findall(title):
        t = tag.lower()
        if t not in _STOPWORDS:
            terms.add(f"#{t}")
    for word in _WORD_RE.findall(title):
        w = word.lower()
        if w not in _STOPWORDS:
            terms.add(w)
    return terms


def discover_and_freeze_topics(
    train_df: pd.DataFrame,
    *,
    min_topics: int = 50,
    max_topics: int = 100,
    min_doc_freq: int = 2,
    output_path: str | Path | None = None,
    seed: int = 42,
    strict: bool = True,
) -> list[dict[str, str]]:
    """Extract topics (hashtags + title keywords) strictly from training titles and freeze."""
    if "title" not in train_df.columns:
        raise ValueError("train_df must contain a 'title' column to discover topics.")
    if "split" in train_df.columns and (train_df["split"] == "final_test").any():
        raise AssertionError("Rule 6 / leakage violation: topics must be frozen from training posts only.")
    if "split" in train_df.columns and (train_df["split"] == "tuning").any():
        raise AssertionError("Leakage violation: topics must be discovered on training posts only.")

    doc_counts: Counter[str] = Counter()
    for raw_title in train_df["title"].fillna("").astype(str):
        for term in _extract_title_terms(raw_title):
            doc_counts[term] += 1

    # Deterministic sort: highest frequency first, then alphabetical.
    ranked_terms = [
        (term, count)
        for term, count in sorted(doc_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if count >= min_doc_freq
    ]
    selected = ranked_terms[:max_topics]

    if strict and len(selected) < min_topics:
        raise ValueError(
            f"Discovered only {len(selected)} topics (min_doc_freq={min_doc_freq}), "
            f"fewer than required min_topics={min_topics}."
        )

    topics: list[dict[str, str]] = []
    for term, _ in selected:
        if term.startswith("#"):
            topics.append({"topic": term, "kind": "hashtag", "term": term[1:]})
        else:
            topics.append({"topic": term, "kind": "keyword", "term": term})

    if output_path is not None:
        save_frozen_topics(topics, output_path, seed=seed)
    return topics


def save_frozen_topics(topics: list[dict[str, str]], output_path: str | Path, *, seed: int = 42) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_split": "train",
        "frozen_before_final_test": True,
        "random_seed": int(seed),
        "topic_count": len(topics),
        "topics": topics,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_frozen_topics(path: str | Path) -> list[dict[str, str]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Frozen topics file not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    topics = data.get("topics")
    if not isinstance(topics, list) or not topics:
        raise ValueError(f"Invalid frozen topics file: {file_path}")
    return topics


def assign_topics(df: pd.DataFrame, topics: list[dict[str, str]]) -> pd.DataFrame:
    """Map each post to matching frozen topics -> DataFrame(channel_id, publish_date, topic)."""
    if "title" not in df.columns or "channel_id" not in df.columns or "publish_date" not in df.columns:
        raise ValueError("df must contain 'channel_id', 'publish_date', and 'title' columns.")

    valid_topics = {t["topic"]: t for t in topics}
    hashtag_map = {t["term"].lower(): t["topic"] for t in valid_topics.values() if t["kind"] == "hashtag"}
    keyword_map = {t["term"].lower(): t["topic"] for t in valid_topics.values() if t["kind"] == "keyword"}

    rows: list[dict[str, Any]] = []
    pub_dates = pd.to_datetime(df["publish_date"], errors="coerce", utc=True).dt.date
    for cid, pub_d, raw_title in zip(df["channel_id"], pub_dates, df["title"].fillna("").astype(str)):
        if pd.isna(pub_d):
            continue
        matched: set[str] = set()
        for tag in _HASHTAG_RE.findall(raw_title):
            key = tag.lower()
            if key in hashtag_map:
                matched.add(hashtag_map[key])
        for word in _WORD_RE.findall(raw_title):
            key = word.lower()
            if key in keyword_map:
                matched.add(keyword_map[key])
        for topic_name in matched:
            rows.append(
                {
                    "channel_id": str(cid),
                    "pub_date": pub_d,
                    "topic": topic_name,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["channel_id", "pub_date", "topic"])
    return pd.DataFrame(rows)


def compute_topic_growth(posts_next_4w: int, posts_last_4w: int, *, smoothing_k: float = 5.0) -> float:
    """Growth = (posts next 4 weeks + 5) / (posts last 4 weeks + 5)."""
    return float((posts_next_4w + smoothing_k) / (posts_last_4w + smoothing_k))


def _linear_slope(values: np.ndarray) -> float:
    n = values.size
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    xm = float(x.mean())
    ym = float(values.mean())
    denom = float(np.sum((x - xm) ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sum((x - xm) * (values - ym)) / denom)


def build_topic_panel(
    topic_posts_df: pd.DataFrame,
    snapshot_dates: list[date],
    *,
    min_posts_prev_8w: int = 10,
    lookback_weeks: int = 8,
    horizon_weeks: int = 4,
    smoothing_k: float = 5.0,
    include_target: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Build leak-free topic feature rows (and optional forward growth label) for snapshot_dates.

    For each snapshot date `d`:
    - Past lookback window: [d - lookback_weeks*7, d)  (strictly < d).
    - Future horizon window (target only): [d, d + horizon_weeks*7).
    - Requires >= min_posts_prev_8w posts in the previous 8 weeks.
    """
    feature_cols = [f"week_minus_{w}" for w in range(1, lookback_weeks + 1)] + [
        "posts_last_4w",
        "posts_prev_4w",
        "posts_last_8w",
        "momentum_4w_ratio",
        "momentum_1w_delta",
        "momentum_2w_ratio",
        "weekly_slope",
        "weekly_std",
        "distinct_creators_4w",
        "distinct_creators_prev_4w",
        "distinct_creators_8w",
        "creator_growth_ratio",
    ]
    validate_feature_columns(feature_cols)

    if topic_posts_df.empty or not snapshot_dates:
        cols = ["snapshot_date", "topic"] + feature_cols + (["posts_next_4w", "growth"] if include_target else [])
        return pd.DataFrame(columns=cols), feature_cols

    work = topic_posts_df.copy()
    work["pub_date"] = pd.to_datetime(work["pub_date"]).dt.date

    lookback_days = lookback_weeks * 7
    half_days = 28
    horizon_days = horizon_weeks * 7

    records: list[dict[str, Any]] = []
    for topic, tgroup in work.groupby("topic", sort=True):
        dates_arr = tgroup["pub_date"].to_numpy()
        creators_arr = tgroup["channel_id"].astype(str).to_numpy()

        for snap_d in snapshot_dates:
            past_start = snap_d - timedelta(days=lookback_days)
            past_mask = (dates_arr >= past_start) & (dates_arr < snap_d)
            n_prev_8w = int(np.sum(past_mask))
            if n_prev_8w < min_posts_prev_8w:
                continue

            past_dates = dates_arr[past_mask]
            past_creators = creators_arr[past_mask]

            # Lagged weekly counts: week_minus_1 is [d-7d, d), week_minus_8 is [d-56d, d-49d)
            weekly_counts: list[int] = []
            for w in range(1, lookback_weeks + 1):
                w_end = snap_d - timedelta(days=(w - 1) * 7)
                w_start = snap_d - timedelta(days=w * 7)
                weekly_counts.append(int(np.sum((past_dates >= w_start) & (past_dates < w_end))))

            last_4w_mask = past_dates >= (snap_d - timedelta(days=half_days))
            prev_4w_mask = ~last_4w_mask
            posts_last_4w = int(np.sum(last_4w_mask))
            posts_prev_4w = int(np.sum(prev_4w_mask))

            # Oldest -> newest for slope
            chrono_weekly = np.array(list(reversed(weekly_counts)), dtype=float)
            creators_4w = int(len(set(past_creators[last_4w_mask])))
            creators_prev_4w = int(len(set(past_creators[prev_4w_mask])))
            creators_8w = int(len(set(past_creators)))

            w1, w2 = weekly_counts[0], weekly_counts[1]
            w3 = weekly_counts[2] if len(weekly_counts) > 2 else 0
            w4 = weekly_counts[3] if len(weekly_counts) > 3 else 0

            rec: dict[str, Any] = {
                "snapshot_date": snap_d.isoformat(),
                "topic": str(topic),
            }
            for w, cnt in enumerate(weekly_counts, start=1):
                rec[f"week_minus_{w}"] = float(cnt)
            rec.update(
                {
                    "posts_last_4w": float(posts_last_4w),
                    "posts_prev_4w": float(posts_prev_4w),
                    "posts_last_8w": float(n_prev_8w),
                    "momentum_4w_ratio": compute_topic_growth(posts_last_4w, posts_prev_4w, smoothing_k=smoothing_k),
                    "momentum_1w_delta": float(w1 - w2),
                    "momentum_2w_ratio": float((w1 + w2 + smoothing_k) / (w3 + w4 + smoothing_k)),
                    "weekly_slope": _linear_slope(chrono_weekly),
                    "weekly_std": float(np.std(chrono_weekly, ddof=1)) if chrono_weekly.size >= 2 else 0.0,
                    "distinct_creators_4w": float(creators_4w),
                    "distinct_creators_prev_4w": float(creators_prev_4w),
                    "distinct_creators_8w": float(creators_8w),
                    "creator_growth_ratio": float((creators_4w + 1.0) / (creators_prev_4w + 1.0)),
                }
            )

            if include_target:
                fut_end = snap_d + timedelta(days=horizon_days)
                posts_next_4w = int(np.sum((dates_arr >= snap_d) & (dates_arr < fut_end)))
                rec["posts_next_4w"] = posts_next_4w
                rec["growth"] = compute_topic_growth(posts_next_4w, posts_last_4w, smoothing_k=smoothing_k)
            records.append(rec)

    panel = pd.DataFrame(records)
    if not panel.empty:
        panel = panel.sort_values(by=["snapshot_date", "topic"]).reset_index(drop=True)
    return panel, feature_cols


def _generate_snapshot_dates(start_d: date, end_d: date, step_days: int) -> list[date]:
    if start_d > end_d:
        return []
    out: list[date] = []
    cur = start_d
    while cur <= end_d:
        out.append(cur)
        cur += timedelta(days=step_days)
    return out


def _growth_to_relevance_grades(panel: pd.DataFrame, *, fastest_fraction: float = 0.20) -> np.ndarray:
    """Convert per-date topic growth into integer relevance grades (0..4) for lambdarank."""
    grades = np.zeros(len(panel), dtype=int)
    for _, idx in panel.groupby("snapshot_date").groups.items():
        g = panel.loc[idx, "growth"].to_numpy(dtype=float)
        if g.size <= 1:
            continue
        # Grade 4 strictly highlights fastest-growing top 20%
        p20, p40, p60, p80 = np.quantile(g, [0.20, 0.40, 0.60, 1.0 - fastest_fraction])
        local = np.zeros(g.size, dtype=int)
        local[g >= p20] = 1
        local[g >= p40] = 2
        local[g >= p60] = 3
        local[g >= p80] = 4
        grades[panel.index.get_indexer(idx)] = local
    return grades


def _hits_in_fastest_k(
    topics: list[str],
    scores: np.ndarray,
    true_growth: np.ndarray,
    *,
    top_k: int = 10,
    fastest_fraction: float = 0.20,
) -> dict[str, Any]:
    n = len(topics)
    k_pick = min(top_k, n)
    k_fast = max(1, int(math.ceil(fastest_fraction * n)))

    # Deterministic tie-breaking by topic name
    true_order = sorted(range(n), key=lambda i: (-float(true_growth[i]), topics[i]))
    fastest_set = set(true_order[:k_fast])

    pred_order = sorted(range(n), key=lambda i: (-float(scores[i]), topics[i]))
    picked = pred_order[:k_pick]
    hits = int(sum(1 for i in picked if i in fastest_set))
    return {
        "n_topics": n,
        "k_pick": k_pick,
        "k_fast": k_fast,
        "hits": hits,
        "hit_rate": float(hits / k_pick) if k_pick > 0 else 0.0,
        "expected_random_hits": float(k_pick * (k_fast / n)) if n > 0 else 0.0,
    }


def backtest_trends_on_tuning(
    df: pd.DataFrame,
    trend_config: TrendConfig,
    split_dates: dict[str, date | None],
    *,
    frozen_topics: list[dict[str, str]] | None = None,
    ranker_factory: Callable[[int, dict[str, Any]], RankerProtocol] | None = None,
    strict_min_topics: bool = True,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Train topic ranker strictly on `train`, backtest strictly on `tuning` dates.

    Leakage guarantees:
    - All rows dated AFTER `tuning_end` are dropped immediately so `final_test`
      is never read or touched (Rule 6).
    - Topics are discovered strictly from `train` posts (<= train_end) and frozen.
    - Training snapshot dates satisfy `d + 28d <= train_end + 1d` (labels stay inside train).
    - Tuning snapshot dates satisfy `tuning_start <= d` and `d + 28d <= tuning_end + 1d`.
    """
    train_end = split_dates["train_end"]
    tuning_start = split_dates["tuning_start"]
    tuning_end = split_dates["tuning_end"]
    if train_end is None or tuning_start is None or tuning_end is None:
        raise ValueError("split_dates must include train_end, tuning_start, and tuning_end.")

    pub_dates = pd.to_datetime(df["publish_date"], errors="coerce", utc=True).dt.date
    # Hard cut: NEVER let final_test rows enter topic discovery, training, or tuning backtest.
    pre_final = df.loc[pub_dates.notna() & (pub_dates <= tuning_end)].copy()
    pre_final_dates = pub_dates.loc[pre_final.index]
    train_only_df = pre_final.loc[pre_final_dates <= train_end].copy()

    if frozen_topics is None:
        topics = discover_and_freeze_topics(
            train_only_df,
            min_topics=trend_config.min_topics,
            max_topics=trend_config.max_topics,
            seed=trend_config.random_seed,
            strict=strict_min_topics,
        )
    else:
        topics = frozen_topics
        if strict_min_topics and len(topics) < trend_config.min_topics:
            raise ValueError(f"Loaded {len(topics)} frozen topics, fewer than min_topics={trend_config.min_topics}.")

    topic_posts = assign_topics(pre_final, topics)
    horizon_days = trend_config.horizon_weeks * 7
    lookback_days = trend_config.lookback_weeks * 7

    min_pub = pre_final_dates.min()
    train_snap_start = min_pub + timedelta(days=lookback_days)
    train_snap_end = train_end - timedelta(days=horizon_days - 1)
    train_snaps = _generate_snapshot_dates(train_snap_start, train_snap_end, trend_config.backtest_step_days)

    tuning_snap_start = tuning_start
    tuning_snap_end = tuning_end - timedelta(days=horizon_days - 1)
    tuning_snaps = _generate_snapshot_dates(tuning_snap_start, tuning_snap_end, trend_config.backtest_step_days)

    train_panel, feature_cols = build_topic_panel(
        topic_posts,
        train_snaps,
        min_posts_prev_8w=trend_config.min_posts_prev_8w,
        lookback_weeks=trend_config.lookback_weeks,
        horizon_weeks=trend_config.horizon_weeks,
        smoothing_k=trend_config.smoothing_k,
        include_target=True,
    )
    tuning_panel, _ = build_topic_panel(
        topic_posts,
        tuning_snaps,
        min_posts_prev_8w=trend_config.min_posts_prev_8w,
        lookback_weeks=trend_config.lookback_weeks,
        horizon_weeks=trend_config.horizon_weeks,
        smoothing_k=trend_config.smoothing_k,
        include_target=True,
    )

    if train_panel.empty:
        raise ValueError("No eligible topic-date rows available in training window.")
    if tuning_panel.empty:
        raise ValueError("No eligible topic-date rows available in tuning backtest window.")

    validate_feature_columns(feature_cols)
    factory = ranker_factory or default_lgbm_ranker_factory
    ranker = factory(trend_config.random_seed, trend_config.lgbm_params)
    y_rel = _growth_to_relevance_grades(train_panel, fastest_fraction=trend_config.fastest_fraction)
    group_sizes = train_panel.groupby("snapshot_date", sort=True).size().tolist()
    ranker.fit(train_panel[feature_cols], y_rel, group=group_sizes)

    tuning_scores = np.asarray(ranker.predict(tuning_panel[feature_cols]), dtype=float)
    tuning_eval = tuning_panel.copy()
    tuning_eval["pred_score"] = tuning_scores

    rng = np.random.default_rng(trend_config.random_seed)
    per_date: list[dict[str, Any]] = []
    lgbm_hits_list: list[int] = []
    mom_hits_list: list[int] = []
    rand_expected_list: list[float] = []
    rand_sim_list: list[float] = []

    for snap_str, g in tuning_eval.groupby("snapshot_date", sort=True):
        topic_list = g["topic"].tolist()
        true_g = g["growth"].to_numpy(dtype=float)
        pred_s = g["pred_score"].to_numpy(dtype=float)
        mom_s = g["momentum_4w_ratio"].to_numpy(dtype=float)

        lgbm_res = _hits_in_fastest_k(
            topic_list, pred_s, true_g, top_k=trend_config.top_k, fastest_fraction=trend_config.fastest_fraction
        )
        mom_res = _hits_in_fastest_k(
            topic_list, mom_s, true_g, top_k=trend_config.top_k, fastest_fraction=trend_config.fastest_fraction
        )

        n = len(topic_list)
        k_pick = lgbm_res["k_pick"]
        k_fast = lgbm_res["k_fast"]
        true_order = sorted(range(n), key=lambda i: (-float(true_g[i]), topic_list[i]))
        fastest_set = set(true_order[:k_fast])
        sim_hits = [
            sum(1 for idx in rng.choice(n, size=k_pick, replace=False) if int(idx) in fastest_set)
            for _ in range(trend_config.random_draws)
        ]
        rand_sim_mean = float(np.mean(sim_hits))

        lgbm_hits_list.append(lgbm_res["hits"])
        mom_hits_list.append(mom_res["hits"])
        rand_expected_list.append(lgbm_res["expected_random_hits"])
        rand_sim_list.append(rand_sim_mean)

        per_date.append(
            {
                "snapshot_date": snap_str,
                "n_eligible_topics": n,
                "k_pick": k_pick,
                "k_fast_20pct": k_fast,
                "lgbm_hits": lgbm_res["hits"],
                "last_month_fastest_hits": mom_res["hits"],
                "random_expected_hits": lgbm_res["expected_random_hits"],
                "random_simulated_mean_hits": rand_sim_mean,
            }
        )

    mean_lgbm = float(np.mean(lgbm_hits_list))
    mean_mom = float(np.mean(mom_hits_list))
    mean_rand_exp = float(np.mean(rand_expected_list))
    mean_rand_sim = float(np.mean(rand_sim_list))

    report: dict[str, Any] = {
        "evaluation_split": "tuning_only",
        "random_seed": trend_config.random_seed,
        "topic_count": len(topics),
        "feature_columns": feature_cols,
        "train_snapshot_count": int(len(train_snaps)),
        "tuning_snapshot_count": int(len(per_date)),
        "train_rows": int(len(train_panel)),
        "tuning_rows": int(len(tuning_panel)),
        "top_k": trend_config.top_k,
        "fastest_fraction": trend_config.fastest_fraction,
        "summary": {
            "lgbm_mean_hits_in_top_20pct": mean_lgbm,
            "last_month_fastest_mean_hits_in_top_20pct": mean_mom,
            "random_expected_mean_hits_in_top_20pct": mean_rand_exp,
            "random_simulated_mean_hits_in_top_20pct": mean_rand_sim,
            "lgbm_minus_last_month": float(mean_lgbm - mean_mom),
            "lgbm_minus_random_expected": float(mean_lgbm - mean_rand_exp),
        },
        "per_date": per_date,
    }
    return topics, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Discover frozen topics, train LightGBM topic ranker, and backtest on tuning dates."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--input", default=None, help="Override collected videos CSV path")
    parser.add_argument("--output", default=None, help="Override output JSON path")
    args = parser.parse_args(argv)

    split_cfg = load_split_config(args.config)
    trend_cfg = load_trend_config(args.config)

    input_path = Path(args.input) if args.input else split_cfg.input_csv
    if not input_path.exists():
        print(f"Input dataset not found: {input_path}. Run data collection first.")
        return 1

    df = pd.read_csv(input_path)
    from src.split import infer_single_collection_date

    col_date = infer_single_collection_date(df, override=split_cfg.collection_date)
    dates = compute_split_dates(
        col_date,
        end_date_offset_days=split_cfg.end_date_offset_days,
        tuning_weeks=split_cfg.tuning_weeks,
        final_test_weeks=split_cfg.final_test_weeks,
    )

    frozen = load_frozen_topics(trend_cfg.frozen_topics_path) if trend_cfg.frozen_topics_path.exists() else None
    topics, report = backtest_trends_on_tuning(df, trend_cfg, dates, frozen_topics=frozen)
    if frozen is None:
        save_frozen_topics(topics, trend_cfg.frozen_topics_path, seed=trend_cfg.random_seed)

    out_path = Path(args.output) if args.output else trend_cfg.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved trend backtest report to {out_path}")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
