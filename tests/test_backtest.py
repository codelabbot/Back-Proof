"""Unit tests for src/backtest.py (compatible with unittest and pytest)."""

from __future__ import annotations

import itertools
import math
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.backtest import (
    BacktestConfig,
    alter_pre_plan_creators,
    build_most_followed_plan,
    get_five_weekly_starts,
    realize_plan_views,
    run_tuning_backtest,
)
from src.planner import PlannerConfig, ProfileWeights
from src.split import compute_split_dates


class _SimpleTopicEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), 5), dtype=float)
        for i, t in enumerate(texts):
            low = t.lower()
            matched = False
            for k in range(5):
                if f"topic{k}" in low:
                    vecs[i, k] = 1.0
                    matched = True
            if not matched:
                vecs[i, 0] = 1.0
        return vecs


def _exact_solver(eligible, step_values, *, budget_inr, cfg):
    n = len(eligible)
    max_k = cfg.max_posts_per_creator
    max_spend = int(math.floor(cfg.max_budget_share_per_creator * budget_inr))
    best_obj = float("-inf")
    best_alloc = None
    for combo in itertools.product(range(max_k + 1), repeat=n):
        if sum(1 for k in combo if k > 0) < cfg.min_creators:
            continue
        if sum(1 for i, k in enumerate(combo) if k > 0 and eligible[i]["is_1m_plus"]) > cfg.max_mega_creators_1m_plus:
            continue
        spend = 0
        ok = True
        obj = 0.0
        for i, k in enumerate(combo):
            c_spend = k * int(eligible[i]["price_per_post_inr"])
            if c_spend > max_spend:
                ok = False
                break
            spend += c_spend
            for j in range(k):
                obj += step_values[i][j]["net_value"]
        if ok and spend <= budget_inr and obj > best_obj:
            best_obj = obj
            best_alloc = {str(eligible[i]["channel_id"]): int(combo[i]) for i in range(n)}
    return ("optimal", best_alloc) if best_alloc is not None else ("infeasible", {})


def _make_planner_cfg() -> PlannerConfig:
    return PlannerConfig(
        random_seed=42,
        default_budget_inr=500_000,
        brief_fit_min_similarity=0.25,
        min_posts_prev_28d=3,
        horizon_days=28,
        max_posts_per_creator=3,
        min_creators=4,
        max_mega_creators_1m_plus=2,
        max_budget_share_per_creator=0.35,
        profiles={
            "Balanced": ProfileWeights("Balanced", risk_lambda=0.30, trend_weight=0.30, auditor_weight=1.0),
        },
    )


def _make_backtest_cfg() -> BacktestConfig:
    from pathlib import Path

    return BacktestConfig(
        random_seed=42,
        n_weekly_starts=5,
        step_days=7,
        horizon_days=28,
        altered_fraction=0.20,
        profile="Balanced",
        output_json=Path("backtest_tuning.json"),
    )


def _build_backtest_panel() -> tuple[pd.DataFrame, dict[str, date | None]]:
    dates = compute_split_dates(date(2026, 12, 26))
    start_d = dates["tuning_start"] - timedelta(days=120)
    end_d = dates["final_test_end"]
    rows = []
    vid = 0
    for c in range(6):
        cid = f"UC{c:02d}"
        cur = start_d
        while cur <= end_d:
            rows.append(
                {
                    "video_id": f"v{vid}",
                    "channel_id": cid,
                    "title": f"Series topic{c % 5} part {vid}",
                    "publish_date": cur.isoformat(),
                    "views": 10000 + c * 2000,
                    "channel_subscriber_count": 50000,
                    "collection_date": "2026-12-26",
                }
            )
            vid += 1
            cur += timedelta(days=5)
    return pd.DataFrame(rows), dates


def _build_candidates_by_date(starts: list[date]) -> dict[date, list[dict]]:
    out = {}
    followers = [1_500_000, 1_200_000, 1_100_000, 150_000, 80_000, 25_000]
    for d in starts:
        out[d] = [
            {
                "channel_id": f"UC{c:02d}",
                "followers": followers[c],
                "brief_fit_similarity": 0.7,
                "posts_prev_28d": 5,
                "usual_views": 10000 + c * 2000,
                "quantile_zs": [-0.2, 0.0, 0.2],
                "publish_probs_ge": [0.95, 0.85, 0.65],
                "trend_score": 0.3 + 0.05 * c,
                "trust_score": 95.0,
            }
            for c in range(6)
        ]
    return out


class TestBacktestPrimitives(unittest.TestCase):
    def test_five_weekly_starts_fit_inside_tuning_window(self) -> None:
        dates = compute_split_dates(date(2026, 12, 26))
        starts = get_five_weekly_starts(dates["tuning_start"], dates["tuning_end"])
        self.assertEqual(len(starts), 5)
        self.assertEqual(starts[0], dates["tuning_start"])
        self.assertEqual(starts[-1] + timedelta(days=27), dates["tuning_end"])

    def test_realize_plan_views_unpublished_and_altered_zero(self) -> None:
        plan_d = date(2026, 8, 10)
        df = pd.DataFrame(
            [
                {"channel_id": "A", "publish_date": "2026-08-12", "views": 100},
                {"channel_id": "A", "publish_date": "2026-08-20", "views": 200},
                {"channel_id": "B", "publish_date": "2026-08-15", "views": 500},
                {"channel_id": "B", "publish_date": "2026-09-20", "views": 9999},  # outside 28d
            ]
        )
        # Bought 3 of A (only 2 published -> 3rd=0), 1 of B (altered -> 0 net)
        res = realize_plan_views(
            {"A": 3, "B": 1},
            df,
            plan_d,
            horizon_days=28,
            altered_creators={"B"},
            price_map={"A": 12000, "B": 40000},
        )
        self.assertEqual(res["posts_bought"], 4)
        self.assertEqual(res["posts_filled"], 3)
        self.assertEqual(res["posts_unpublished"], 1)
        self.assertEqual(res["realized_views_raw"], 800.0)
        self.assertEqual(res["realized_views_net"], 300.0)
        self.assertEqual(res["wasted_spend_on_altered_inr"], 40000)

    def test_most_followed_round_robin_respects_caps(self) -> None:
        cfg = _make_planner_cfg()
        starts = [date(2026, 8, 10)]
        cands = _build_candidates_by_date(starts)[starts[0]]
        # Budget 500k, max 35% = 175k -> 1M+ (300k/post) cannot be selected under 175k cap!
        plan = build_most_followed_plan(cands, cfg, budget_inr=1_000_000)
        self.assertLessEqual(plan["total_spend_inr"], 1_000_000)
        self.assertLessEqual(plan["n_selected_1m_plus"], 2)
        for cid, k in plan["allocation"].items():
            self.assertLessEqual(k, 3)

    def test_alter_pre_plan_rejects_future_posts(self) -> None:
        plan_d = date(2026, 8, 10)
        bad_df = pd.DataFrame(
            [{"video_id": "v1", "channel_id": "A", "publish_date": "2026-08-10", "views": 100, "title": "hi"}]
        )
        with self.assertRaises(AssertionError):
            alter_pre_plan_creators(bad_df, ["A"], plan_d, seed=42)


class TestFullTuningBacktest(unittest.TestCase):
    def test_backtest_ignores_final_test_and_runs_all_ablations(self) -> None:
        df_a, dates = _build_backtest_panel()
        df_b = df_a.copy()
        ft_mask = pd.to_datetime(df_b["publish_date"]).dt.date >= dates["final_test_start"]
        df_b.loc[ft_mask, "views"] = 999_999_999

        starts = get_five_weekly_starts(dates["tuning_start"], dates["tuning_end"])
        cands = _build_candidates_by_date(starts)
        p_cfg = _make_planner_cfg()
        b_cfg = _make_backtest_cfg()
        emb = _SimpleTopicEmbedder()

        rep_a = run_tuning_backtest(
            df_a,
            dates["tuning_start"],
            dates["tuning_end"],
            cands,
            p_cfg,
            b_cfg,
            embedder=emb,
            solver_fn=_exact_solver,
        )
        rep_b = run_tuning_backtest(
            df_b,
            dates["tuning_start"],
            dates["tuning_end"],
            cands,
            p_cfg,
            b_cfg,
            embedder=emb,
            solver_fn=_exact_solver,
        )

        self.assertEqual(rep_a["evaluation_split"], "tuning_only")
        self.assertEqual(len(rep_a["plan_dates"]), 5)
        self.assertEqual(rep_a["clean_summary"], rep_b["clean_summary"])
        self.assertEqual(rep_a["auditor_stress_test"]["summary"], rep_b["auditor_stress_test"]["summary"])

        expected_strategies = {
            "full_planner",
            "no_intel",
            "no_trend",
            "no_auditor",
            "baseline_planner_usual_no_trend_no_auditor",
            "most_followed",
        }
        self.assertEqual(set(rep_a["clean_summary"].keys()), expected_strategies)
        self.assertEqual(set(rep_a["auditor_stress_test"]["summary"].keys()), expected_strategies)
        self.assertTrue(rep_a["auditor_stress_test"]["altered_by_date"])


if __name__ == "__main__":
    unittest.main()
