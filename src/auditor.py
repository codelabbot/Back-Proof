"""Creator trust auditor, brief fit, avoid-list, and anomaly-injection evaluation.

Signals (no subscriber count; uses src.split.history() when prediction_date is given):
    1. Spike detector: robust z-score on log1p(views) inside sliding 2-week (14-day)
       windows with >= 2 posts.
    2. Long posting gap: maximum inter-post gap relative to the creator's own
       median posting rhythm.
    3. Topic drift: cosine distance between the embedding centroid of the latest
       5 titles and the centroid of earlier titles.
    4. Brief fit: cosine similarity between campaign brief and creator's recent titles.
    5. Avoid-list check: blocked channel IDs, channel names, or title keywords.

Synthetic injection evaluation:
    - 50 random creators per draw, alter 10:
        * 3 "spike": views x5 in a random 2-week period with >= 2 posts
        * 3 "gap": delete a continuous interior stretch covering ~1/3 of history
        * 4 "drift": replace the last 5 posts' titles with an unrelated creator's
    - Flag the 10 least trusted creators.
    - Tune signal weights on development draws, then report on 20 separate draws
      overall and by anomaly type.
    - Baseline: largest jump, where a jump between two consecutive posts is
      min(views[i-1] / usual[i-1], views[i] / usual[i]).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from src.intel import TextEmbedder, default_sentence_embedder, load_intel_config
from src.split import history, load_split_config


@dataclass(frozen=True)
class AuditorConfig:
    random_seed: int
    spike_window_days: int
    spike_min_posts_in_window: int
    spike_multiplier: float
    drift_recent_posts: int
    usual_window_posts: int
    sample_creators: int
    n_spike_altered: int
    n_gap_altered: int
    n_drift_altered: int
    flag_top_n: int
    dev_draws: int
    eval_draws: int
    spike_floor: float
    spike_scale: float
    gap_floor: float
    gap_scale: float
    drift_floor: float
    drift_scale: float
    weight_spike: float
    weight_gap: float
    weight_drift: float
    output_json: Path


@dataclass(frozen=True)
class TrustWeights:
    spike_floor: float = 1.5
    spike_scale: float = 2.0
    gap_floor: float = 2.0
    gap_scale: float = 3.0
    drift_floor: float = 0.25
    drift_scale: float = 0.35
    weight_spike: float = 1.0
    weight_gap: float = 1.0
    weight_drift: float = 1.0


def load_auditor_config(config_path: str | Path = "config.yaml") -> AuditorConfig:
    """Load auditor settings and random_seed from config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "random_seed" not in raw or raw["random_seed"] is None:
        raise ValueError("config.yaml must define random_seed (Rule 3).")

    ac = raw.get("auditor") or {}
    return AuditorConfig(
        random_seed=int(raw["random_seed"]),
        spike_window_days=int(ac.get("spike_window_days", 14)),
        spike_min_posts_in_window=int(ac.get("spike_min_posts_in_window", 2)),
        spike_multiplier=float(ac.get("spike_multiplier", 5.0)),
        drift_recent_posts=int(ac.get("drift_recent_posts", 5)),
        usual_window_posts=int(ac.get("usual_window_posts", 10)),
        sample_creators=int(ac.get("sample_creators", 50)),
        n_spike_altered=int(ac.get("n_spike_altered", 3)),
        n_gap_altered=int(ac.get("n_gap_altered", 3)),
        n_drift_altered=int(ac.get("n_drift_altered", 4)),
        flag_top_n=int(ac.get("flag_top_n", 10)),
        dev_draws=int(ac.get("dev_draws", 10)),
        eval_draws=int(ac.get("eval_draws", 20)),
        spike_floor=float(ac.get("spike_floor", 1.5)),
        spike_scale=float(ac.get("spike_scale", 2.0)),
        gap_floor=float(ac.get("gap_floor", 2.0)),
        gap_scale=float(ac.get("gap_scale", 3.0)),
        drift_floor=float(ac.get("drift_floor", 0.25)),
        drift_scale=float(ac.get("drift_scale", 0.35)),
        weight_spike=float(ac.get("weight_spike", 1.0)),
        weight_gap=float(ac.get("weight_gap", 1.0)),
        weight_drift=float(ac.get("weight_drift", 1.0)),
        output_json=Path(ac.get("output_json", "reports/auditor_eval.json")),
    )


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return matrix / safe


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def _sort_creator_posts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_ts"] = pd.to_datetime(out["publish_date"], errors="coerce", utc=True)
    out = out.dropna(subset=["_ts"]).sort_values("_ts", kind="mergesort").reset_index(drop=True)
    return out


def compute_spike_signal(
    hist_df: pd.DataFrame,
    *,
    window_days: int = 14,
    min_posts: int = 2,
) -> dict[str, Any]:
    """Robust z-score on log1p(views) inside sliding 2-week windows with 2+ posts."""
    work = _sort_creator_posts(hist_df)
    if "views" not in work.columns or len(work) < min_posts:
        return {"max_robust_z": 0.0, "window_start": None, "window_end": None, "window_posts": 0}

    views = pd.to_numeric(work["views"], errors="coerce").to_numpy(dtype=float)
    valid_mask = np.isfinite(views) & (views >= 0)
    work = work.loc[valid_mask].reset_index(drop=True)
    views = views[valid_mask]
    if len(work) < min_posts:
        return {"max_robust_z": 0.0, "window_start": None, "window_end": None, "window_posts": 0}

    lv = np.log1p(views)
    med = float(np.median(lv))
    mad = float(np.median(np.abs(lv - med)))
    scale = max(1.4826 * mad, float(np.std(lv, ddof=1)) if lv.size >= 2 else 0.0, 0.1)
    # Use a floor against near-constant synthetic histories so 5x spikes stand out cleanly.
    robust_scale = max(1.4826 * mad, 0.15) if mad > 0 else max(scale * 0.25, 0.15)
    z_scores = (lv - med) / robust_scale

    ts_arr = work["_ts"].to_numpy()
    best_z = float("-inf")
    best_start: str | None = None
    best_end: str | None = None
    best_n = 0

    for i in range(len(work)):
        start_ts = work["_ts"].iloc[i]
        end_ts = start_ts + pd.Timedelta(days=window_days)
        j = i
        while j < len(work) and work["_ts"].iloc[j] < end_ts:
            j += 1
        win_n = j - i
        if win_n < min_posts:
            continue
        win_z = float(np.median(z_scores[i:j]))
        if win_z > best_z:
            best_z = win_z
            best_start = start_ts.date().isoformat()
            best_end = work["_ts"].iloc[j - 1].date().isoformat()
            best_n = int(win_n)

    if best_z == float("-inf"):
        return {"max_robust_z": 0.0, "window_start": None, "window_end": None, "window_posts": 0}

    return {
        "max_robust_z": float(max(0.0, best_z)),
        "window_start": best_start,
        "window_end": best_end,
        "window_posts": best_n,
    }


def compute_gap_signal(hist_df: pd.DataFrame) -> dict[str, Any]:
    """Longest posting gap relative to the creator's own median posting rhythm."""
    work = _sort_creator_posts(hist_df)
    if len(work) < 3:
        return {
            "max_gap_days": 0.0,
            "median_gap_days": 0.0,
            "gap_ratio": 1.0,
            "gap_robust_z": 0.0,
            "gap_start": None,
            "gap_end": None,
        }

    diffs = work["_ts"].diff().dropna().dt.total_seconds().to_numpy(dtype=float) / 86400.0
    max_idx = int(np.argmax(diffs))
    max_gap = float(diffs[max_idx])
    med_gap = float(np.median(diffs))
    mad_gap = float(np.median(np.abs(diffs - med_gap)))
    scale = max(1.4826 * mad_gap, 1.0)
    ratio = max_gap / max(med_gap, 1.0)
    robust_z = (max_gap - med_gap) / scale

    return {
        "max_gap_days": max_gap,
        "median_gap_days": med_gap,
        "gap_ratio": float(ratio),
        "gap_robust_z": float(max(0.0, robust_z)),
        "gap_start": work["_ts"].iloc[max_idx].date().isoformat(),
        "gap_end": work["_ts"].iloc[max_idx + 1].date().isoformat(),
    }


def compute_topic_drift_signal(
    hist_df: pd.DataFrame,
    embedder: TextEmbedder,
    *,
    recent_posts: int = 5,
    embedding_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Cosine distance of latest `recent_posts` (5) title embeddings from earlier titles."""
    work = _sort_creator_posts(hist_df)
    if "title" not in work.columns or len(work) <= recent_posts:
        return {"cosine_distance": 0.0, "recent_count": 0, "earlier_count": 0}

    titles = ["" if pd.isna(t) else str(t) for t in work["title"].tolist()]
    if embedding_cache is not None:
        missing = [t for t in set(titles) if t not in embedding_cache]
        if missing:
            encoded = _normalize_rows(np.asarray(embedder.encode(missing), dtype=float))
            for txt, vec in zip(missing, encoded):
                embedding_cache[txt] = vec
        embs = np.vstack([embedding_cache[t] for t in titles])
    else:
        embs = _normalize_rows(np.asarray(embedder.encode(titles), dtype=float))

    recent_centroid = _normalize_vec(np.mean(embs[-recent_posts:], axis=0))
    earlier_centroid = _normalize_vec(np.mean(embs[:-recent_posts], axis=0))
    cosine_sim = float(np.clip(np.dot(recent_centroid, earlier_centroid), -1.0, 1.0))
    cosine_dist = float(1.0 - cosine_sim)
    return {
        "cosine_distance": cosine_dist,
        "recent_count": int(recent_posts),
        "earlier_count": int(len(titles) - recent_posts),
    }


def compute_brief_fit(
    hist_df: pd.DataFrame,
    brief_text: str | None,
    embedder: TextEmbedder | None,
    *,
    recent_posts: int = 10,
) -> dict[str, Any] | None:
    """Cosine similarity between campaign brief and creator's recent titles."""
    if not brief_text or embedder is None or "title" not in hist_df.columns or hist_df.empty:
        return None
    work = _sort_creator_posts(hist_df).tail(recent_posts)
    titles = ["" if pd.isna(t) else str(t) for t in work["title"].tolist()]
    vecs = _normalize_rows(np.asarray(embedder.encode([brief_text] + titles), dtype=float))
    brief_vec = vecs[0]
    creator_vec = _normalize_vec(np.mean(vecs[1:], axis=0))
    sim = float(np.clip(np.dot(brief_vec, creator_vec), -1.0, 1.0))
    return {
        "cosine_similarity": sim,
        "fit_score_0_100": float(max(0.0, min(100.0, (sim + 1.0) * 50.0))),
        "titles_used": len(titles),
    }


def check_avoid_list(
    creator_id: str,
    hist_df: pd.DataFrame,
    *,
    channel_name: str | None = None,
    avoid_channel_ids: Iterable[str] = (),
    avoid_names: Iterable[str] = (),
    avoid_keywords: Iterable[str] = (),
) -> dict[str, Any]:
    """Check whether a creator hits blocked IDs, names, or title keywords."""
    reasons: list[str] = []
    cid_lower = str(creator_id).strip().lower()
    blocked_ids = {str(x).strip().lower() for x in avoid_channel_ids if str(x).strip()}
    matched_id = cid_lower in blocked_ids
    if matched_id:
        reasons.append(f"Avoid-list match: channel ID `{creator_id}` is blocked.")

    matched_name = False
    if channel_name:
        cname_lower = str(channel_name).strip().lower()
        blocked_names = {str(x).strip().lower() for x in avoid_names if str(x).strip()}
        if cname_lower in blocked_names:
            matched_name = True
            reasons.append(f"Avoid-list match: channel name `{channel_name}` is blocked.")

    matched_keywords: list[str] = []
    if avoid_keywords and "title" in hist_df.columns and not hist_df.empty:
        all_titles = " \n ".join(hist_df["title"].fillna("").astype(str)).lower()
        for kw in sorted({str(k).strip().lower() for k in avoid_keywords if str(k).strip()}):
            if kw in all_titles:
                matched_keywords.append(kw)
        if matched_keywords:
            reasons.append(f"Avoid-list keyword(s) found in recent titles: {', '.join(matched_keywords)}.")

    return {
        "blocked": bool(matched_id or matched_name or matched_keywords),
        "matched_id": matched_id,
        "matched_name": matched_name,
        "matched_keywords": matched_keywords,
        "reasons": reasons,
    }


def score_creator_trust(
    creator_id: str,
    hist_df: pd.DataFrame,
    *,
    embedder: TextEmbedder | None = None,
    weights: TrustWeights | None = None,
    spike_window_days: int = 14,
    spike_min_posts: int = 2,
    drift_recent_posts: int = 5,
    brief_text: str | None = None,
    channel_name: str | None = None,
    avoid_channel_ids: Iterable[str] = (),
    avoid_names: Iterable[str] = (),
    avoid_keywords: Iterable[str] = (),
    embedding_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute creator trust score in (0, 100] with plain-language reasons."""
    w = weights or TrustWeights()
    spike = compute_spike_signal(hist_df, window_days=spike_window_days, min_posts=spike_min_posts)
    gap = compute_gap_signal(hist_df)
    drift = (
        compute_topic_drift_signal(
            hist_df,
            embedder,
            recent_posts=drift_recent_posts,
            embedding_cache=embedding_cache,
        )
        if embedder is not None
        else {"cosine_distance": 0.0, "recent_count": 0, "earlier_count": 0}
    )

    spike_sev = max(0.0, (spike["max_robust_z"] - w.spike_floor) / max(w.spike_scale, 1e-6))
    gap_sev = max(0.0, (gap["gap_ratio"] - w.gap_floor) / max(w.gap_scale, 1e-6))
    drift_sev = max(0.0, (drift["cosine_distance"] - w.drift_floor) / max(w.drift_scale, 1e-6))

    risk = w.weight_spike * spike_sev + w.weight_gap * gap_sev + w.weight_drift * drift_sev
    trust_score = float(100.0 * math.exp(-risk))

    reasons: list[str] = []
    if spike_sev > 0.0:
        reasons.append(
            f"2-week view spike: robust z={spike['max_robust_z']:.2f} across {spike['window_posts']} "
            f"posts ({spike['window_start']} to {spike['window_end']})."
        )
    if gap_sev > 0.0:
        reasons.append(
            f"Long posting gap: {gap['max_gap_days']:.1f} days vs typical {gap['median_gap_days']:.1f} days "
            f"({gap['gap_ratio']:.2f}x rhythm, {gap['gap_start']} to {gap['gap_end']})."
        )
    if drift_sev > 0.0:
        reasons.append(
            f"Topic drift: latest {drift['recent_count']} titles have cosine distance "
            f"{drift['cosine_distance']:.2f} from {drift['earlier_count']} earlier titles."
        )

    avoid = check_avoid_list(
        creator_id,
        hist_df,
        channel_name=channel_name,
        avoid_channel_ids=avoid_channel_ids,
        avoid_names=avoid_names,
        avoid_keywords=avoid_keywords,
    )
    reasons.extend(avoid["reasons"])
    if not reasons:
        reasons.append("No major anomalies detected.")

    brief_fit = compute_brief_fit(hist_df, brief_text, embedder)
    return {
        "channel_id": str(creator_id),
        "trust_score": trust_score,
        "risk_score": float(risk),
        "severities": {"spike": spike_sev, "gap": gap_sev, "drift": drift_sev},
        "signals": {"spike": spike, "gap": gap, "drift": drift},
        "brief_fit": brief_fit,
        "avoid_list": avoid,
        "reasons": reasons,
    }


def audit_creator_at_date(
    creator_id: str,
    prediction_date: date | str,
    posts_df: pd.DataFrame,
    *,
    embedder: TextEmbedder | None = None,
    weights: TrustWeights | None = None,
    min_lag_days: int = 7,
    **kwargs: Any,
) -> dict[str, Any]:
    """Leak-free creator audit using strictly src.split.history()."""
    hist = history(creator_id, prediction_date, posts_df=posts_df, min_lag_days=min_lag_days)
    return score_creator_trust(creator_id, hist, embedder=embedder, weights=weights, **kwargs)


def compute_largest_jump_baseline(hist_df: pd.DataFrame, *, usual_window: int = 10) -> float:
    """Strictly causal baseline anomaly score: max over consecutive eligible posts of min(views[i-1]/usual[i-1], views[i]/usual[i])."""
    work = _sort_creator_posts(hist_df)
    if "views" not in work.columns or len(work) < usual_window + 2:
        return 0.0
    views = pd.to_numeric(work["views"], errors="coerce").dropna().to_numpy(dtype=float)
    views = np.maximum(views, 0.0)
    if len(views) < usual_window + 2:
        return 0.0

    # Strictly causal: compute usual[i] ONLY from prior posts [i - usual_window : i].
    ratios = np.full(len(views), np.nan, dtype=float)
    for i in range(usual_window, len(views)):
        usual_i = max(float(np.median(views[i - usual_window : i])), 1.0)
        ratios[i] = views[i] / usual_i

    valid_ratios = ratios[usual_window:]
    jumps = np.minimum(valid_ratios[:-1], valid_ratios[1:])
    return float(np.max(jumps))


def _inject_spike_2w(df: pd.DataFrame, rng: np.random.Generator, *, window_days: int = 14, multiplier: float = 5.0) -> pd.DataFrame:
    work = _sort_creator_posts(df)
    candidates: list[list[int]] = []
    for i in range(len(work)):
        start_ts = work["_ts"].iloc[i]
        end_ts = start_ts + pd.Timedelta(days=window_days)
        idxs = [j for j in range(i, len(work)) if work["_ts"].iloc[j] < end_ts]
        if len(idxs) >= 2:
            candidates.append(idxs)
    if not candidates:
        raise ValueError(f"Creator {df['channel_id'].iloc[0]} lacks any 2-week window with 2+ posts.")
    chosen = candidates[int(rng.integers(0, len(candidates)))]
    work.loc[chosen, "views"] = work.loc[chosen, "views"].astype(float) * multiplier
    return work.drop(columns=["_ts"])


def _inject_gap_one_third(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    work = _sort_creator_posts(df)
    n = len(work)
    k = max(1, int(round(n / 3.0)))
    # Ensure strictly interior stretch so deleting it creates a real gap between surviving posts.
    if n - k < 2:
        raise ValueError(f"Creator history too short ({n}) to delete 1/3 interior stretch.")
    start = int(rng.integers(1, n - k))
    keep_mask = np.ones(n, dtype=bool)
    keep_mask[start : start + k] = False
    return work.loc[keep_mask].drop(columns=["_ts"]).reset_index(drop=True)


def _inject_drift_last5(df: pd.DataFrame, donor_df: pd.DataFrame, *, recent_posts: int = 5) -> pd.DataFrame:
    work = _sort_creator_posts(df)
    donor = _sort_creator_posts(donor_df)
    if len(work) < recent_posts or len(donor) < recent_posts:
        raise ValueError("Both target and donor creators need at least 5 posts for drift injection.")
    donor_titles = donor["title"].iloc[-recent_posts:].tolist()
    work.loc[work.index[-recent_posts:], "title"] = donor_titles
    return work.drop(columns=["_ts"])


def generate_injection_draw(
    creator_histories: dict[str, pd.DataFrame],
    *,
    seed: int,
    sample_creators: int = 50,
    n_spike: int = 3,
    n_gap: int = 3,
    n_drift: int = 4,
    spike_window_days: int = 14,
    spike_multiplier: float = 5.0,
    drift_recent_posts: int = 5,
    embedder: TextEmbedder | None = None,
    embedding_cache: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Sample 50 random creators and alter 10 (3 spike, 3 gap, 4 drift)."""
    rng = np.random.default_rng(seed)
    all_ids = sorted(creator_histories.keys())
    total_altered = n_spike + n_gap + n_drift
    if len(all_ids) < sample_creators:
        raise ValueError(f"Need at least {sample_creators} creators, got {len(all_ids)}.")

    chosen_idx = rng.choice(len(all_ids), size=sample_creators, replace=False)
    selected_ids = [all_ids[int(i)] for i in chosen_idx]
    altered_ids = selected_ids[:total_altered]

    spike_ids = altered_ids[:n_spike]
    gap_ids = altered_ids[n_spike : n_spike + n_gap]
    drift_ids = altered_ids[n_spike + n_gap :]

    labels: dict[str, str] = {cid: "clean" for cid in selected_ids}
    draw_data: dict[str, pd.DataFrame] = {cid: creator_histories[cid].copy() for cid in selected_ids}

    for cid in spike_ids:
        draw_data[cid] = _inject_spike_2w(
            draw_data[cid], rng, window_days=spike_window_days, multiplier=spike_multiplier
        )
        labels[cid] = "spike"

    for cid in gap_ids:
        draw_data[cid] = _inject_gap_one_third(draw_data[cid], rng)
        labels[cid] = "gap"

    # Choose the most unrelated donor creator available (outside altered_ids) when embedder is given.
    clean_pool = [cid for cid in all_ids if cid not in set(altered_ids)]
    for cid in drift_ids:
        if embedder is not None and len(clean_pool) > 1:
            target_titles = draw_data[cid]["title"].fillna("").astype(str).tolist()
            t_vecs = _normalize_rows(
                np.vstack(
                    [
                        embedding_cache[t]
                        if (embedding_cache is not None and t in embedding_cache)
                        else _normalize_vec(np.asarray(embedder.encode([t]), dtype=float)[0])
                        for t in target_titles[-drift_recent_posts:]
                    ]
                )
            )
            t_centroid = _normalize_vec(np.mean(t_vecs, axis=0))
            best_donor = clean_pool[0]
            best_sim = float("inf")
            for donor_cid in clean_pool:
                if donor_cid == cid:
                    continue
                d_titles = creator_histories[donor_cid]["title"].fillna("").astype(str).tolist()[-drift_recent_posts:]
                d_vecs = _normalize_rows(
                    np.vstack(
                        [
                            embedding_cache[t]
                            if (embedding_cache is not None and t in embedding_cache)
                            else _normalize_vec(np.asarray(embedder.encode([t]), dtype=float)[0])
                            for t in d_titles
                        ]
                    )
                )
                d_centroid = _normalize_vec(np.mean(d_vecs, axis=0))
                sim = float(np.dot(t_centroid, d_centroid))
                if sim < best_sim:
                    best_sim = sim
                    best_donor = donor_cid
            donor_id = best_donor
        else:
            candidates = [c for c in clean_pool if c != cid]
            donor_id = candidates[int(rng.integers(0, len(candidates)))]
        draw_data[cid] = _inject_drift_last5(
            draw_data[cid], creator_histories[donor_id], recent_posts=drift_recent_posts
        )
        labels[cid] = "drift"

    return draw_data, labels


def _score_draw(
    draw_data: dict[str, pd.DataFrame],
    labels: dict[str, str],
    embedder: TextEmbedder,
    weights: TrustWeights,
    *,
    flag_top_n: int = 10,
    cfg: AuditorConfig,
    embedding_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    trust_rows = []
    jump_rows = []
    for cid, h_df in draw_data.items():
        res = score_creator_trust(
            cid,
            h_df,
            embedder=embedder,
            weights=weights,
            spike_window_days=cfg.spike_window_days,
            spike_min_posts=cfg.spike_min_posts_in_window,
            drift_recent_posts=cfg.drift_recent_posts,
            embedding_cache=embedding_cache,
        )
        trust_rows.append((cid, res["trust_score"]))
        jump_rows.append((cid, compute_largest_jump_baseline(h_df, usual_window=cfg.usual_window_posts)))

    # Flag 10 least trusted (ascending trust_score)
    flagged_auditor = {cid for cid, _ in sorted(trust_rows, key=lambda kv: (kv[1], kv[0]))[:flag_top_n]}
    # Flag top 10 largest jump (descending jump)
    flagged_baseline = {cid for cid, _ in sorted(jump_rows, key=lambda kv: (-kv[1], kv[0]))[:flag_top_n]}

    altered = {cid for cid, lbl in labels.items() if lbl != "clean"}
    out: dict[str, Any] = {
        "auditor_overall_recall": float(len(flagged_auditor & altered) / max(len(altered), 1)),
        "baseline_overall_recall": float(len(flagged_baseline & altered) / max(len(altered), 1)),
        "auditor_by_type": {},
        "baseline_by_type": {},
    }
    for kind in ("spike", "gap", "drift"):
        kind_ids = {cid for cid, lbl in labels.items() if lbl == kind}
        denom = max(len(kind_ids), 1)
        out["auditor_by_type"][kind] = float(len(flagged_auditor & kind_ids) / denom)
        out["baseline_by_type"][kind] = float(len(flagged_baseline & kind_ids) / denom)
    return out


def _aggregate_draws(draw_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_draws": len(draw_metrics),
        "auditor_overall_recall_mean": float(np.mean([m["auditor_overall_recall"] for m in draw_metrics])),
        "auditor_overall_recall_std": float(np.std([m["auditor_overall_recall"] for m in draw_metrics])),
        "baseline_overall_recall_mean": float(np.mean([m["baseline_overall_recall"] for m in draw_metrics])),
        "baseline_overall_recall_std": float(np.std([m["baseline_overall_recall"] for m in draw_metrics])),
        "auditor_recall_by_type": {},
        "baseline_recall_by_type": {},
    }
    for kind in ("spike", "gap", "drift"):
        out["auditor_recall_by_type"][kind] = float(np.mean([m["auditor_by_type"][kind] for m in draw_metrics]))
        out["baseline_recall_by_type"][kind] = float(np.mean([m["baseline_by_type"][kind] for m in draw_metrics]))
    return out


def tune_and_evaluate_auditor(
    creator_histories: dict[str, pd.DataFrame],
    embedder: TextEmbedder,
    cfg: AuditorConfig,
    *,
    weight_grid: list[TrustWeights] | None = None,
) -> dict[str, Any]:
    """Tune weights on development draws, then report on 20 separate evaluation draws."""
    embedding_cache: dict[str, np.ndarray] = {}

    # Pre-warm embedding cache for all titles once.
    all_titles = sorted(
        {
            "" if pd.isna(t) else str(t)
            for h in creator_histories.values()
            if "title" in h.columns
            for t in h["title"].tolist()
        }
    )
    if all_titles:
        embs = _normalize_rows(np.asarray(embedder.encode(all_titles), dtype=float))
        for txt, vec in zip(all_titles, embs):
            embedding_cache[txt] = vec

    base_seed = cfg.random_seed
    dev_seeds = [base_seed + 1000 + i for i in range(cfg.dev_draws)]
    eval_seeds = [base_seed + 5000 + i for i in range(cfg.eval_draws)]

    if weight_grid is None:
        weight_grid = [
            TrustWeights(
                spike_floor=cfg.spike_floor,
                spike_scale=cfg.spike_scale,
                gap_floor=cfg.gap_floor,
                gap_scale=cfg.gap_scale,
                drift_floor=cfg.drift_floor,
                drift_scale=cfg.drift_scale,
                weight_spike=ws,
                weight_gap=wg,
                weight_drift=wd,
            )
            for ws in (0.75, 1.0, 1.5)
            for wg in (0.75, 1.0, 1.5)
            for wd in (1.0, 1.5, 2.0)
        ]

    # Build dev draws once so all candidate weights are compared fairly.
    dev_draws = [
        generate_injection_draw(
            creator_histories,
            seed=s,
            sample_creators=cfg.sample_creators,
            n_spike=cfg.n_spike_altered,
            n_gap=cfg.n_gap_altered,
            n_drift=cfg.n_drift_altered,
            spike_window_days=cfg.spike_window_days,
            spike_multiplier=cfg.spike_multiplier,
            drift_recent_posts=cfg.drift_recent_posts,
            embedder=embedder,
            embedding_cache=embedding_cache,
        )
        for s in dev_seeds
    ]

    best_weights = weight_grid[0]
    best_score = (-1.0, -1.0)
    best_dev_agg: dict[str, Any] = {}
    for w in weight_grid:
        metrics = [
            _score_draw(d_data, d_labels, embedder, w, flag_top_n=cfg.flag_top_n, cfg=cfg, embedding_cache=embedding_cache)
            for d_data, d_labels in dev_draws
        ]
        agg = _aggregate_draws(metrics)
        min_type = min(agg["auditor_recall_by_type"].values())
        score = (agg["auditor_overall_recall_mean"], min_type)
        if score > best_score:
            best_score = score
            best_weights = w
            best_dev_agg = agg

    # Evaluate on 20 completely separate draws.
    eval_draws_metrics = []
    for s in eval_seeds:
        d_data, d_labels = generate_injection_draw(
            creator_histories,
            seed=s,
            sample_creators=cfg.sample_creators,
            n_spike=cfg.n_spike_altered,
            n_gap=cfg.n_gap_altered,
            n_drift=cfg.n_drift_altered,
            spike_window_days=cfg.spike_window_days,
            spike_multiplier=cfg.spike_multiplier,
            drift_recent_posts=cfg.drift_recent_posts,
            embedder=embedder,
            embedding_cache=embedding_cache,
        )
        eval_draws_metrics.append(
            _score_draw(
                d_data,
                d_labels,
                embedder,
                best_weights,
                flag_top_n=cfg.flag_top_n,
                cfg=cfg,
                embedding_cache=embedding_cache,
            )
        )

    eval_agg = _aggregate_draws(eval_draws_metrics)
    return {
        "random_seed": cfg.random_seed,
        "dev_seeds": dev_seeds,
        "eval_seeds": eval_seeds,
        "selected_weights": best_weights.__dict__,
        "dev_summary": best_dev_agg,
        "eval_summary": eval_agg,
        "protocol": {
            "sample_creators": cfg.sample_creators,
            "n_spike_altered": cfg.n_spike_altered,
            "n_gap_altered": cfg.n_gap_altered,
            "n_drift_altered": cfg.n_drift_altered,
            "flag_top_n": cfg.flag_top_n,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run creator trust auditor injection tuning and 20-draw evaluation."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--input", default=None, help="Override collected videos CSV path")
    parser.add_argument("--output", default=None, help="Override output JSON path")
    args = parser.parse_args(argv)

    split_cfg = load_split_config(args.config)
    intel_cfg = load_intel_config(args.config)
    aud_cfg = load_auditor_config(args.config)

    input_path = Path(args.input) if args.input else split_cfg.input_csv
    if not input_path.exists():
        print(f"Input dataset not found: {input_path}. Run data collection first.")
        return 1

    df = pd.read_csv(input_path)
    # Exclude final_test and post-tuning dates from auditor tuning/eval by default (Rule 6).
    from src.split import compute_split_dates, infer_single_collection_date

    col_date = infer_single_collection_date(df, override=split_cfg.collection_date)
    dates = compute_split_dates(
        col_date,
        end_date_offset_days=split_cfg.end_date_offset_days,
        tuning_weeks=split_cfg.tuning_weeks,
        final_test_weeks=split_cfg.final_test_weeks,
    )
    pub_dates = pd.to_datetime(df["publish_date"], errors="coerce", utc=True).dt.date
    safe_df = df.loc[pub_dates.notna() & (pub_dates <= dates["tuning_end"])].copy()

    creator_histories = {
        str(cid): g.copy().reset_index(drop=True)
        for cid, g in safe_df.groupby("channel_id")
        if len(g) >= 15
    }
    embedder = default_sentence_embedder(intel_cfg.embedding_model)
    report = tune_and_evaluate_auditor(creator_histories, embedder, aud_cfg)

    out_path = Path(args.output) if args.output else aud_cfg.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved auditor evaluation to {out_path}")
    print(json.dumps(report["eval_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
