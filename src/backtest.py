"""Five-week tuning-only backtest for BackProof planner, baselines, and ablations.

Protocol:
- Window start dates: first day of each of the first 5 weeks of the tuning
  window ([tuning_start + 7*w for w in range(5)]). Each plan evaluates realized
  views over the next 28 days ([d, d + 28d)), which ends exactly inside tuning
  (never touches final_test — Rule 6).
- Realized views: sum views of the first min(k_bought, n_published) posts
  published in [d, d + 28d). Unpublished bought posts contribute 0 views.
- Baselines:
    1. `most_followed`: round-robin 1 post each from most to least followed,
       repeating up to 3 posts per creator while respecting budget, 35% cap,
       and max 2 creators with 1M+ followers.
    2. `baseline_planner_usual_no_trend_no_auditor`: optimizer using usual
       result (z = 0) and training quantile range, with Trend and Auditor off.
- Leave-one-agent-out ablations:
    * `full_planner`
    * `no_intel` (usual + baseline range, Trend + Auditor on)
    * `no_trend` (Intel + Auditor on, Trend off)
    * `no_auditor` (Intel + Trend on, Auditor off)
- Auditor stress test:
    * Alter 20% of eligible creators on each date using ONLY pre-plan posts
      (publish_date < d), cycling spike (x5 in 2w), gap (1/3 deleted), and
      drift (last 5 titles replaced with unrelated creator).
    * Re-run Auditor strictly on the tampered pre-plan posts.
    * Count realized views / value spent on altered creators as 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from src.auditor import (
    TrustWeights,
    _inject_drift_last5,
    _inject_gap_one_third,
    _inject_spike_2w,
    score_creator_trust,
)
from src.intel import TextEmbedder
from src.planner import (
    PlannerConfig,
    ProfileWeights,
    optimize_plan,
    screen_candidates,
)
from src.split import history


@dataclass(frozen=True)
class BacktestConfig:
    random_seed: int
    n_weekly_starts: int
    step_days: int
    horizon_days: int
    altered_fraction: float
    profile: str
    output_json: Path


def load_backtest_config(config_path: str | Path = "config.yaml") -> BacktestConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "random_seed" not in raw or raw["random_seed"] is None:
        raise ValueError("config.yaml must define random_seed (Rule 3).")

    bc = raw.get("backtest") or {}
    return BacktestConfig(
        random_seed=int(raw["random_seed"]),
        n_weekly_starts=int(bc.get("n_weekly_starts", 5)),
        step_days=int(bc.get("step_days", 7)),
        horizon_days=int(bc.get("horizon_days", 28)),
        altered_fraction=float(bc.get("altered_fraction", 0.20)),
        profile=str(bc.get("profile", "Balanced")),
        output_json=Path(bc.get("output_json", "reports/backtest_tuning.json")),
    )


def get_five_weekly_starts(
    window_start: date,
    window_end: date,
    *,
    n_weeks: int = 5,
    step_days: int = 7,
    horizon_days: int = 28,
) -> list[date]:
    """Return the first day of each of the first `n_weeks` weeks inside the window."""
    starts: list[date] = []
    for w in range(n_weeks):
        d = window_start + timedelta(days=w * step_days)
        # Enforce forward 28-day outcome stays completely inside [window_start, window_end]
        if d + timedelta(days=horizon_days - 1) > window_end:
            raise ValueError(
                f"Week {w + 1} start {d} + {horizon_days}d exceeds window_end {window_end}."
            )
        starts.append(d)
    return starts


def realize_plan_views(
    allocation: dict[str, int],
    posts_df: pd.DataFrame,
    plan_date: date,
    *,
    horizon_days: int = 28,
    altered_creators: set[str] | None = None,
    price_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Sum realized views of bought posts published in [plan_date, plan_date + horizon_days).

    Unpublished bought posts count as 0. Any altered creator (Auditor stress test)
    counts as 0 views and is logged as wasted spend.
    """
    altered = altered_creators or set()
    end_date = plan_date + timedelta(days=horizon_days)

    pub_dates = pd.to_datetime(posts_df["publish_date"], errors="coerce", utc=True).dt.date
    window_df = posts_df.loc[pub_dates.notna() & (pub_dates >= plan_date) & (pub_dates < end_date)].copy()
    window_df["_pub_ts"] = pd.to_datetime(window_df["publish_date"], errors="coerce", utc=True)

    total_views_raw = 0.0
    total_views_net = 0.0
    total_bought = 0
    total_published_filled = 0
    total_unpublished = 0
    wasted_spend_inr = 0
    altered_selected = 0
    per_creator: dict[str, dict[str, Any]] = {}

    for cid, k_bought in sorted(allocation.items()):
        k = int(k_bought)
        if k <= 0:
            continue
        total_bought += k
        c_posts = (
            window_df[window_df["channel_id"].astype(str) == str(cid)]
            .sort_values("_pub_ts", kind="mergesort")
        )
        views_arr = pd.to_numeric(c_posts["views"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        filled = min(k, len(views_arr))
        unpub = k - filled
        raw_v = float(np.sum(np.maximum(views_arr[:filled], 0.0)))
        is_alt = str(cid) in altered
        net_v = 0.0 if is_alt else raw_v

        if is_alt:
            altered_selected += 1
            if price_map and cid in price_map:
                wasted_spend_inr += k * int(price_map[cid])

        total_published_filled += filled
        total_unpublished += unpub
        total_views_raw += raw_v
        total_views_net += net_v
        per_creator[str(cid)] = {
            "posts_bought": k,
            "posts_published": filled,
            "posts_unpublished": unpub,
            "views_raw": raw_v,
            "views_net": net_v,
            "is_altered": is_alt,
        }

    return {
        "realized_views_raw": total_views_raw,
        "realized_views_net": total_views_net,
        "posts_bought": total_bought,
        "posts_filled": total_published_filled,
        "posts_unpublished": total_unpublished,
        "altered_creators_selected": altered_selected,
        "wasted_spend_on_altered_inr": int(wasted_spend_inr),
        "per_creator": per_creator,
    }


def build_most_followed_plan(
    candidates: list[dict[str, Any]],
    cfg: PlannerConfig,
    *,
    budget_inr: int | None = None,
) -> dict[str, Any]:
    """Baseline: 1 post each from most to least followed, then repeat pass 2 and 3 up to max_posts."""
    budget = int(cfg.default_budget_inr if budget_inr is None else budget_inr)
    max_spend_each = int(math.floor(cfg.max_budget_share_per_creator * budget))
    eligible, rejected = screen_candidates(candidates, cfg)

    ordered = sorted(
        eligible,
        key=lambda c: (-float(c.get("followers", 0) or 0), str(c["channel_id"])),
    )

    alloc: dict[str, int] = {str(c["channel_id"]): 0 for c in ordered}
    spend_by_creator: dict[str, int] = {str(c["channel_id"]): 0 for c in ordered}
    selected_mega: set[str] = set()
    total_spend = 0

    for _round in range(cfg.max_posts_per_creator):
        added_this_round = False
        for cand in ordered:
            cid = str(cand["channel_id"])
            price = int(cand["price_per_post_inr"])
            if alloc[cid] >= cfg.max_posts_per_creator:
                continue
            if total_spend + price > budget:
                continue
            if spend_by_creator[cid] + price > max_spend_each:
                continue
            if cand["is_1m_plus"] and cid not in selected_mega:
                if len(selected_mega) >= cfg.max_mega_creators_1m_plus:
                    continue
                selected_mega.add(cid)
            alloc[cid] += 1
            spend_by_creator[cid] += price
            total_spend += price
            added_this_round = True
        if not added_this_round:
            break

    n_selected = sum(1 for v in alloc.values() if v > 0)
    return {
        "status": "feasible" if n_selected >= cfg.min_creators else "infeasible",
        "budget_inr": budget,
        "total_spend_inr": total_spend,
        "n_selected_creators": n_selected,
        "n_selected_1m_plus": len(selected_mega),
        "allocation": alloc,
        "rejected": rejected,
    }


def _profile_variant(base: ProfileWeights, name: str, *, trend_on: bool, auditor_on: bool) -> ProfileWeights:
    return ProfileWeights(
        name=name,
        risk_lambda=base.risk_lambda,
        trend_weight=base.trend_weight if trend_on else 0.0,
        auditor_weight=base.auditor_weight if auditor_on else 0.0,
    )


def _apply_usual_baseline_predictions(candidates: list[dict[str, Any]], baseline_range_z: tuple[float, float]) -> list[dict[str, Any]]:
    q_low, q_high = baseline_range_z
    out: list[dict[str, Any]] = []
    for cand in candidates:
        clone = dict(cand)
        clone["quantile_zs"] = [float(q_low), 0.0, float(q_high)]
        out.append(clone)
    return out


def alter_pre_plan_creators(
    pre_plan_df: pd.DataFrame,
    eligible_ids: list[str],
    plan_date: date,
    *,
    seed: int,
    altered_fraction: float = 0.20,
    min_lag_days: int = 7,
) -> tuple[pd.DataFrame, set[str], dict[str, str]]:
    """Alter 20% of eligible creators using ONLY pre-plan posts (publish_date < plan_date)."""
    if not eligible_ids:
        return pre_plan_df.copy(), set(), {}

    pub_dates = pd.to_datetime(pre_plan_df["publish_date"], errors="coerce", utc=True).dt.date
    if (pub_dates >= plan_date).any():
        raise AssertionError("Leakage violation: alter_pre_plan_creators received posts dated >= plan_date.")

    rng = np.random.default_rng(seed)
    sorted_ids = sorted(set(str(c) for c in eligible_ids))
    n_alter = max(1, int(round(len(sorted_ids) * altered_fraction)))
    n_alter = min(n_alter, len(sorted_ids))

    chosen_idx = rng.choice(len(sorted_ids), size=n_alter, replace=False)
    altered_ids = [sorted_ids[int(i)] for i in sorted(chosen_idx)]
    altered_set = set(altered_ids)
    clean_donors = [cid for cid in sorted_ids if cid not in altered_set]

    kinds = ("spike", "gap", "drift")
    altered_types: dict[str, str] = {}
    frames: list[pd.DataFrame] = []

    for cid, g in pre_plan_df.groupby("channel_id", sort=False):
        cid_s = str(cid)
        if cid_s not in altered_set:
            frames.append(g.copy())
            continue

        idx_in_alt = altered_ids.index(cid_s)
        kind = kinds[idx_in_alt % len(kinds)]
        hist_c = history(cid_s, plan_date, posts_df=pre_plan_df, min_lag_days=min_lag_days)
        # Keep non-history recent rows (<7d before plan_date) untouched if present
        non_hist_mask = ~g["video_id"].isin(hist_c["video_id"]) if ("video_id" in g.columns and "video_id" in hist_c.columns) else pd.Series(False, index=g.index)

        mutated = hist_c.copy()
        try:
            if kind == "spike" and len(mutated) >= 2:
                mutated = _inject_spike_2w(mutated, rng, window_days=14, multiplier=5.0)
            elif kind == "gap" and len(mutated) >= 6:
                mutated = _inject_gap_one_third(mutated, rng)
            elif kind == "drift" and len(mutated) >= 5 and clean_donors:
                donor_id = clean_donors[idx_in_alt % len(clean_donors)]
                donor_hist = history(donor_id, plan_date, posts_df=pre_plan_df, min_lag_days=min_lag_days)
                mutated = _inject_drift_last5(mutated, donor_hist, recent_posts=5)
            else:
                # Fallback to views x5 spike if creator history is too short for gap/drift
                mutated["views"] = pd.to_numeric(mutated["views"], errors="coerce").fillna(0.0) * 5.0
                kind = "spike"
        except ValueError:
            mutated["views"] = pd.to_numeric(mutated["views"], errors="coerce").fillna(0.0) * 5.0
            kind = "spike"

        altered_types[cid_s] = kind
        if non_hist_mask.any():
            frames.append(pd.concat([mutated, g.loc[non_hist_mask].copy()], ignore_index=True))
        else:
            frames.append(mutated)

    return pd.concat(frames, ignore_index=True), altered_set, altered_types


def run_tuning_backtest(
    posts_df: pd.DataFrame,
    tuning_start: date,
    tuning_end: date,
    candidates_by_date: dict[date, list[dict[str, Any]]],
    planner_cfg: PlannerConfig,
    backtest_cfg: BacktestConfig,
    *,
    baseline_range_z: tuple[float, float] = (-0.5, 0.5),
    embedder: TextEmbedder | None = None,
    trust_weights: TrustWeights | None = None,
    solver_fn: Callable[..., tuple[str, dict[str, int]]] | None = None,
    min_lag_days: int = 7,
) -> dict[str, Any]:
    """Run the 5-week tuning-only backtest across baselines, ablations, and 20% Auditor test.

    Hard guard: immediately drops all posts dated after `tuning_end` so
    `final_test` is never read (Rule 6).
    """
    pub_dates = pd.to_datetime(posts_df["publish_date"], errors="coerce", utc=True).dt.date
    safe_posts = posts_df.loc[pub_dates.notna() & (pub_dates <= tuning_end)].copy()
    safe_pub_dates = pd.to_datetime(safe_posts["publish_date"], errors="coerce", utc=True).dt.date

    starts = get_five_weekly_starts(
        tuning_start,
        tuning_end,
        n_weeks=backtest_cfg.n_weekly_starts,
        step_days=backtest_cfg.step_days,
        horizon_days=backtest_cfg.horizon_days,
    )

    base_prof = planner_cfg.profiles[backtest_cfg.profile]
    ablation_profiles: dict[str, tuple[ProfileWeights, bool]] = {
        "full_planner": (
            _profile_variant(base_prof, "full_planner", trend_on=True, auditor_on=True),
            False,
        ),
        "no_intel": (
            _profile_variant(base_prof, "no_intel", trend_on=True, auditor_on=True),
            True,
        ),
        "no_trend": (
            _profile_variant(base_prof, "no_trend", trend_on=False, auditor_on=True),
            False,
        ),
        "no_auditor": (
            _profile_variant(base_prof, "no_auditor", trend_on=True, auditor_on=False),
            False,
        ),
        "baseline_planner_usual_no_trend_no_auditor": (
            _profile_variant(base_prof, "baseline_planner", trend_on=False, auditor_on=False),
            True,
        ),
    }

    strategy_names = list(ablation_profiles.keys()) + ["most_followed"]
    clean_runs: dict[str, list[dict[str, Any]]] = {name: [] for name in strategy_names}
    auditor_stress_runs: dict[str, list[dict[str, Any]]] = {name: [] for name in strategy_names}
    altered_meta_by_date: dict[str, dict[str, str]] = {}

    for w_idx, plan_d in enumerate(starts):
        cands = candidates_by_date.get(plan_d, [])
        if not cands:
            raise ValueError(f"No candidate list supplied for tuning week start {plan_d}.")

        elig_cands, _ = screen_candidates(cands, planner_cfg)
        elig_ids = [str(c["channel_id"]) for c in elig_cands]
        price_map = {str(c["channel_id"]): int(c["price_per_post_inr"]) for c in elig_cands}

        # --- Standard (unaltered) tuning backtest ---
        for name, (prof, use_usual) in ablation_profiles.items():
            cfg_copy = PlannerConfig(
                random_seed=planner_cfg.random_seed,
                default_budget_inr=planner_cfg.default_budget_inr,
                brief_fit_min_similarity=planner_cfg.brief_fit_min_similarity,
                min_posts_prev_28d=planner_cfg.min_posts_prev_28d,
                horizon_days=planner_cfg.horizon_days,
                max_posts_per_creator=planner_cfg.max_posts_per_creator,
                min_creators=planner_cfg.min_creators,
                max_mega_creators_1m_plus=planner_cfg.max_mega_creators_1m_plus,
                max_budget_share_per_creator=planner_cfg.max_budget_share_per_creator,
                profiles={name: prof},
            )
            eff_cands = _apply_usual_baseline_predictions(cands, baseline_range_z) if use_usual else cands
            plan = optimize_plan(eff_cands, cfg_copy, profile_name=name, solver_fn=solver_fn)
            alloc = {s["channel_id"]: s["posts"] for s in plan.get("selected", [])}
            realized = realize_plan_views(alloc, safe_posts, plan_d, horizon_days=backtest_cfg.horizon_days, price_map=price_map)
            clean_runs[name].append(
                {
                    "plan_date": plan_d.isoformat(),
                    "status": plan["status"],
                    "spend_inr": plan.get("total_spend_inr", 0),
                    **{k: realized[k] for k in ("realized_views_raw", "realized_views_net", "posts_bought", "posts_filled", "posts_unpublished")},
                }
            )

        mf_plan = build_most_followed_plan(cands, planner_cfg)
        mf_real = realize_plan_views(mf_plan["allocation"], safe_posts, plan_d, horizon_days=backtest_cfg.horizon_days, price_map=price_map)
        clean_runs["most_followed"].append(
            {
                "plan_date": plan_d.isoformat(),
                "status": mf_plan["status"],
                "spend_inr": mf_plan["total_spend_inr"],
                **{k: mf_real[k] for k in ("realized_views_raw", "realized_views_net", "posts_bought", "posts_filled", "posts_unpublished")},
            }
        )

        # --- Auditor stress test: alter 20% of eligible creators using ONLY pre-plan posts ---
        pre_plan_df = safe_posts.loc[safe_pub_dates < plan_d].copy()
        altered_pre_df, altered_set, altered_types = alter_pre_plan_creators(
            pre_plan_df,
            elig_ids,
            plan_d,
            seed=backtest_cfg.random_seed + 100 + w_idx,
            altered_fraction=backtest_cfg.altered_fraction,
            min_lag_days=min_lag_days,
        )
        altered_meta_by_date[plan_d.isoformat()] = altered_types

        # Re-score trust_score strictly from altered pre-plan history
        tampered_cands: list[dict[str, Any]] = []
        for cand in cands:
            clone = dict(cand)
            cid = str(clone["channel_id"])
            if cid in set(elig_ids):
                hist_c = history(cid, plan_d, posts_df=altered_pre_df, min_lag_days=min_lag_days)
                audit = score_creator_trust(cid, hist_c, embedder=embedder, weights=trust_weights)
                clone["trust_score"] = audit["trust_score"]
            tampered_cands.append(clone)

        for name, (prof, use_usual) in ablation_profiles.items():
            cfg_copy = PlannerConfig(
                random_seed=planner_cfg.random_seed,
                default_budget_inr=planner_cfg.default_budget_inr,
                brief_fit_min_similarity=planner_cfg.brief_fit_min_similarity,
                min_posts_prev_28d=planner_cfg.min_posts_prev_28d,
                horizon_days=planner_cfg.horizon_days,
                max_posts_per_creator=planner_cfg.max_posts_per_creator,
                min_creators=planner_cfg.min_creators,
                max_mega_creators_1m_plus=planner_cfg.max_mega_creators_1m_plus,
                max_budget_share_per_creator=planner_cfg.max_budget_share_per_creator,
                profiles={name: prof},
            )
            eff_cands = _apply_usual_baseline_predictions(tampered_cands, baseline_range_z) if use_usual else tampered_cands
            plan = optimize_plan(eff_cands, cfg_copy, profile_name=name, solver_fn=solver_fn)
            alloc = {s["channel_id"]: s["posts"] for s in plan.get("selected", [])}
            realized = realize_plan_views(
                alloc,
                safe_posts,
                plan_d,
                horizon_days=backtest_cfg.horizon_days,
                altered_creators=altered_set,
                price_map=price_map,
            )
            auditor_stress_runs[name].append(
                {
                    "plan_date": plan_d.isoformat(),
                    "status": plan["status"],
                    "spend_inr": plan.get("total_spend_inr", 0),
                    "altered_creators_selected": realized["altered_creators_selected"],
                    "wasted_spend_on_altered_inr": realized["wasted_spend_on_altered_inr"],
                    "realized_views_net": realized["realized_views_net"],
                    "realized_views_raw": realized["realized_views_raw"],
                }
            )

        mf_tampered = build_most_followed_plan(tampered_cands, planner_cfg)
        mf_treal = realize_plan_views(
            mf_tampered["allocation"],
            safe_posts,
            plan_d,
            horizon_days=backtest_cfg.horizon_days,
            altered_creators=altered_set,
            price_map=price_map,
        )
        auditor_stress_runs["most_followed"].append(
            {
                "plan_date": plan_d.isoformat(),
                "status": mf_tampered["status"],
                "spend_inr": mf_tampered["total_spend_inr"],
                "altered_creators_selected": mf_treal["altered_creators_selected"],
                "wasted_spend_on_altered_inr": mf_treal["wasted_spend_on_altered_inr"],
                "realized_views_net": mf_treal["realized_views_net"],
                "realized_views_raw": mf_treal["realized_views_raw"],
            }
        )

    def _summarize(runs_dict: dict[str, list[dict[str, Any]]], *, stress: bool) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for name, items in runs_dict.items():
            entry: dict[str, Any] = {
                "n_weeks": len(items),
                "mean_realized_views_net": float(np.mean([r["realized_views_net"] for r in items])),
                "mean_realized_views_raw": float(np.mean([r["realized_views_raw"] for r in items])),
                "mean_spend_inr": float(np.mean([r["spend_inr"] for r in items])),
            }
            if stress:
                entry["mean_wasted_spend_on_altered_inr"] = float(
                    np.mean([r["wasted_spend_on_altered_inr"] for r in items])
                )
                entry["mean_altered_selected"] = float(
                    np.mean([r["altered_creators_selected"] for r in items])
                )
            summary[name] = entry
        return summary

    return {
        "evaluation_split": "tuning_only",
        "random_seed": backtest_cfg.random_seed,
        "plan_dates": [d.isoformat() for d in starts],
        "baseline_range_z": list(baseline_range_z),
        "clean_summary": _summarize(clean_runs, stress=False),
        "clean_runs": clean_runs,
        "auditor_stress_test": {
            "altered_fraction": backtest_cfg.altered_fraction,
            "altered_by_date": altered_meta_by_date,
            "summary": _summarize(auditor_stress_runs, stress=True),
            "runs": auditor_stress_runs,
        },
    }
