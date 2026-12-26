"""Unit tests for src/planner.py (compatible with unittest and pytest).

Uses an exact brute-force/backtracking integer solver for unit tests so all
constraints and objective terms are verified even before `ortools` is installed.
"""

from __future__ import annotations

import itertools
import math
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.planner import (
    PlannerConfig,
    ProfileWeights,
    PublishProbabilityModel,
    build_publish_probability_dataset,
    expected_views_from_quantiles,
    optimize_plan,
    price_per_post_inr,
    screen_candidates,
)


def _exact_bruteforce_solver(eligible, step_values, *, budget_inr, cfg):
    """Exact small-instance solver matching OR-Tools CpModel constraints for tests."""
    n = len(eligible)
    max_k = cfg.max_posts_per_creator
    max_spend = int(math.floor(cfg.max_budget_share_per_creator * budget_inr))
    best_obj = float("-inf")
    best_alloc = None

    for combo in itertools.product(range(max_k + 1), repeat=n):
        n_sel = sum(1 for k in combo if k > 0)
        if n_sel < cfg.min_creators:
            continue
        n_1m = sum(1 for i, k in enumerate(combo) if k > 0 and eligible[i]["is_1m_plus"])
        if n_1m > cfg.max_mega_creators_1m_plus:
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
        if not ok or spend > budget_inr:
            continue
        if obj > best_obj:
            best_obj = obj
            best_alloc = {str(eligible[i]["channel_id"]): int(combo[i]) for i in range(n)}

    if best_alloc is None:
        return "infeasible", {}
    return "optimal", best_alloc


def _make_cfg(**overrides) -> PlannerConfig:
    defaults = dict(
        random_seed=42,
        default_budget_inr=1_000_000,
        brief_fit_min_similarity=0.25,
        min_posts_prev_28d=3,
        horizon_days=28,
        max_posts_per_creator=3,
        min_creators=4,
        max_mega_creators_1m_plus=2,
        max_budget_share_per_creator=0.35,
        profiles={
            "Cautious": ProfileWeights("Cautious", risk_lambda=0.65, trend_weight=0.10, auditor_weight=0.60),
            "Balanced": ProfileWeights("Balanced", risk_lambda=0.35, trend_weight=0.25, auditor_weight=0.35),
            "Bold": ProfileWeights("Bold", risk_lambda=0.10, trend_weight=0.50, auditor_weight=0.15),
        },
    )
    defaults.update(overrides)
    return PlannerConfig(**defaults)


def _sample_candidates() -> list[dict]:
    return [
        # Eligible 1M+ creator (strong trend, high trust)
        {
            "channel_id": "M1",
            "followers": 1_500_000,
            "brief_fit_similarity": 0.65,
            "posts_prev_28d": 5,
            "usual_views": 500_000,
            "quantile_zs": [-0.3, -0.1, 0.0, 0.2, 0.4],
            "publish_probs_ge": [0.95, 0.80, 0.55],
            "trend_score": 0.8,
            "trust_score": 95.0,
        },
        # Eligible 1M+ creator #2 (risky auditor score)
        {
            "channel_id": "M2",
            "followers": 2_000_000,
            "brief_fit_similarity": 0.60,
            "posts_prev_28d": 4,
            "usual_views": 480_000,
            "quantile_zs": [-0.8, -0.3, 0.0, 0.2, 0.5],
            "publish_probs_ge": [0.90, 0.70, 0.45],
            "trend_score": 0.9,
            "trust_score": 35.0,
        },
        # Eligible 1M+ creator #3 (tests max 2 1M+ cap!)
        {
            "channel_id": "M3",
            "followers": 1_200_000,
            "brief_fit_similarity": 0.55,
            "posts_prev_28d": 6,
            "usual_views": 420_000,
            "quantile_zs": [-0.2, -0.1, 0.0, 0.1, 0.2],
            "publish_probs_ge": [0.92, 0.75, 0.50],
            "trend_score": 0.1,
            "trust_score": 90.0,
        },
        # Mid-tier creator A
        {
            "channel_id": "A",
            "followers": 150_000,
            "brief_fit_similarity": 0.70,
            "posts_prev_28d": 6,
            "usual_views": 80_000,
            "quantile_zs": [-0.2, -0.1, 0.0, 0.15, 0.3],
            "publish_probs_ge": [0.95, 0.85, 0.65],
            "trend_score": 0.4,
            "trust_score": 92.0,
        },
        # Mid-tier creator B (high trust, steady)
        {
            "channel_id": "B",
            "followers": 80_000,
            "brief_fit_similarity": 0.55,
            "posts_prev_28d": 5,
            "usual_views": 65_000,
            "quantile_zs": [-0.15, -0.05, 0.0, 0.1, 0.2],
            "publish_probs_ge": [0.96, 0.88, 0.70],
            "trend_score": 0.2,
            "trust_score": 98.0,
        },
        # Small creator C (cheap, high value/INR)
        {
            "channel_id": "C",
            "followers": 25_000,
            "brief_fit_similarity": 0.50,
            "posts_prev_28d": 8,
            "usual_views": 22_000,
            "quantile_zs": [-0.2, -0.1, 0.0, 0.1, 0.2],
            "publish_probs_ge": [0.98, 0.90, 0.80],
            "trend_score": 0.6,
            "trust_score": 96.0,
        },
        # Ineligible: too few posts
        {
            "channel_id": "BAD_POSTS",
            "followers": 20_000,
            "brief_fit_similarity": 0.80,
            "posts_prev_28d": 2,
            "usual_views": 50_000,
            "quantile_zs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "publish_probs_ge": [0.5, 0.2, 0.1],
        },
        # Ineligible: poor brief fit
        {
            "channel_id": "BAD_FIT",
            "followers": 20_000,
            "brief_fit_similarity": 0.10,
            "posts_prev_28d": 5,
            "usual_views": 50_000,
            "quantile_zs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "publish_probs_ge": [0.8, 0.6, 0.4],
        },
        # Ineligible: avoid-list
        {
            "channel_id": "BAD_AVOID",
            "followers": 20_000,
            "brief_fit_similarity": 0.80,
            "posts_prev_28d": 5,
            "usual_views": 50_000,
            "quantile_zs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "publish_probs_ge": [0.8, 0.6, 0.4],
            "avoid_blocked": True,
            "avoid_reasons": ["Avoid-list match: channel ID blocked."],
        },
    ]


class TestPricingAndEligibility(unittest.TestCase):
    def test_exact_follower_price_bands(self) -> None:
        self.assertEqual(price_per_post_inr(9_999), (5_000, "<10k", False))
        self.assertEqual(price_per_post_inr(10_000), (12_000, "10k-49,999", False))
        self.assertEqual(price_per_post_inr(49_999), (12_000, "10k-49,999", False))
        self.assertEqual(price_per_post_inr(50_000), (40_000, "50k-249,999", False))
        self.assertEqual(price_per_post_inr(249_999), (40_000, "50k-249,999", False))
        self.assertEqual(price_per_post_inr(250_000), (120_000, "250k-999,999", False))
        self.assertEqual(price_per_post_inr(999_999), (120_000, "250k-999,999", False))
        self.assertEqual(price_per_post_inr(1_000_000), (300_000, "1M+", True))
        self.assertEqual(price_per_post_inr(None), (None, None, False))

    def test_expected_views_formula(self) -> None:
        # usual * mean(exp(z)) - 1; for all z=0 -> usual - 1
        self.assertAlmostEqual(expected_views_from_quantiles(1000.0, [0.0, 0.0, 0.0]), 999.0)
        expected = 1000.0 * float(np.mean(np.exp([-0.2, 0.0, 0.2]))) - 1.0
        self.assertAlmostEqual(expected_views_from_quantiles(1000.0, [-0.2, 0.0, 0.2]), expected)

    def test_screen_candidates_rejects_with_reasons(self) -> None:
        cfg = _make_cfg()
        elig, rej = screen_candidates(_sample_candidates(), cfg)
        self.assertEqual(len(elig), 6)
        rej_ids = {r["channel_id"] for r in rej}
        self.assertEqual(rej_ids, {"BAD_POSTS", "BAD_FIT", "BAD_AVOID"})


class TestPublishProbabilityModel(unittest.TestCase):
    def test_train_evaluate_and_monotonic_probs(self) -> None:
        rows = []
        base = date(2026, 1, 1)
        for c in range(10):
            cid = f"UC{c}"
            step = 5 if c < 5 else 25  # first 5 post frequently, next 5 rarely
            d = base
            while d <= base + timedelta(days=200):
                rows.append(
                    {
                        "channel_id": cid,
                        "publish_date": d.isoformat(),
                        "views": 1000,
                        "channel_subscriber_count": 99999,
                    }
                )
                d += timedelta(days=step)
        df = pd.DataFrame(rows)
        train_snaps = [base + timedelta(days=70), base + timedelta(days=84)]
        eval_snaps = [base + timedelta(days=120), base + timedelta(days=134)]

        train_ds = build_publish_probability_dataset(df, train_snaps, min_lag_days=7)
        eval_ds = build_publish_probability_dataset(df, eval_snaps, min_lag_days=7)
        self.assertNotIn("channel_subscriber_count", train_ds.columns)

        model = PublishProbabilityModel(max_k=3, random_seed=42).fit(train_ds)
        probs = model.predict_proba_ge(eval_ds)
        self.assertEqual(probs.shape, (len(eval_ds), 3))
        # Monotonicity: P(>=1) >= P(>=2) >= P(>=3)
        self.assertTrue(np.all(probs[:, 0] >= probs[:, 1]))
        self.assertTrue(np.all(probs[:, 1] >= probs[:, 2]))

        metrics = model.evaluate(eval_ds)
        for key in ("ge_1", "ge_2", "ge_3"):
            self.assertIn("brier_score", metrics[key])
            self.assertIn("log_loss", metrics[key])
            self.assertLess(metrics[key]["brier_score"], 0.25)


class TestOptimizerAndProfiles(unittest.TestCase):
    def test_constraints_disagreements_profiles_and_sensitivities(self) -> None:
        cfg = _make_cfg()
        cands = _sample_candidates()

        plans = {}
        for profile in ("Cautious", "Balanced", "Bold"):
            plan = optimize_plan(cands, cfg, budget_inr=1_000_000, profile_name=profile, solver_fn=_exact_bruteforce_solver)
            self.assertEqual(plan["status"], "optimal")
            self.assertLessEqual(plan["total_spend_inr"], 1_000_000)
            self.assertGreaterEqual(plan["n_selected_creators"], 4)
            self.assertLessEqual(plan["n_selected_1m_plus"], 2)
            for s in plan["selected"]:
                self.assertLessEqual(s["posts"], 3)
                self.assertLessEqual(s["spend_inr"], 350_000)
                # Separate visible terms must sum to net_value
                self.assertAlmostEqual(
                    s["base_value"] - s["risk_penalty"] + s["trend_boost"] - s["auditor_penalty"],
                    s["net_value"],
                    places=5,
                )
            self.assertTrue(plan["what_would_change_plan"])
            plans[profile] = plan

        # Cautious penalizes risky M2 more heavily than Bold
        m2_cautious = next((s for s in plans["Cautious"]["selected"] if s["channel_id"] == "M2"), None)
        m2_bold = next((s for s in plans["Bold"]["selected"] if s["channel_id"] == "M2"), None)
        if m2_cautious is not None and m2_bold is not None:
            self.assertGreater(m2_cautious["auditor_penalty"], m2_bold["auditor_penalty"])
        # Disagreement log entries contain required fields
        for d in plans["Balanced"]["disagreements"]:
            for key in ("agent_views", "decision", "allocation_before", "allocation_after", "reason"):
                self.assertIn(key, d)

    def test_infeasible_when_fewer_than_4_eligible(self) -> None:
        cfg = _make_cfg()
        tiny = _sample_candidates()[:2]
        plan = optimize_plan(tiny, cfg, solver_fn=_exact_bruteforce_solver)
        self.assertEqual(plan["status"], "infeasible")


if __name__ == "__main__":
    unittest.main()
