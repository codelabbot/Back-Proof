"""Unit tests for api/service.py (compatible with unittest and pytest; runs even without FastAPI installed)."""

from __future__ import annotations

import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path

from api.service import (
    approve_plan_action,
    build_plan_action,
    chat_action,
    explain_disagreements_action,
    get_artifacts_status,
    get_health,
    get_public_config,
    get_report_content,
    get_usage_logs,
    parse_brief_action,
)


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


def _cands() -> list[dict]:
    return [
        {"channel_id": "A", "followers": 100_000, "brief_fit_similarity": 0.7, "posts_prev_28d": 6, "usual_views": 80_000, "quantile_zs": [-0.2, 0.0, 0.2], "publish_probs_ge": [0.9, 0.8, 0.6], "trend_score": 0.5, "trust_score": 95.0},
        {"channel_id": "B", "followers": 120_000, "brief_fit_similarity": 0.6, "posts_prev_28d": 5, "usual_views": 70_000, "quantile_zs": [-0.3, 0.0, 0.2], "publish_probs_ge": [0.9, 0.75, 0.5], "trend_score": 0.2, "trust_score": 45.0},
        {"channel_id": "C", "followers": 30_000, "brief_fit_similarity": 0.6, "posts_prev_28d": 7, "usual_views": 25_000, "quantile_zs": [-0.1, 0.0, 0.1], "publish_probs_ge": [0.95, 0.9, 0.8], "trend_score": 0.6, "trust_score": 92.0},
        {"channel_id": "D", "followers": 250_000, "brief_fit_similarity": 0.55, "posts_prev_28d": 5, "usual_views": 130_000, "quantile_zs": [-0.2, 0.0, 0.2], "publish_probs_ge": [0.9, 0.7, 0.5], "trend_score": 0.3, "trust_score": 90.0},
        {"channel_id": "LOW_FIT", "followers": 50_000, "brief_fit_similarity": 0.05, "posts_prev_28d": 6, "usual_views": 40_000, "quantile_zs": [0.0, 0.0, 0.0], "publish_probs_ge": [0.9, 0.7, 0.5]},
    ]


class TestAPIService(unittest.TestCase):
    def test_health_public_config_and_reports_allowlist(self) -> None:
        h = get_health()
        self.assertEqual(h["status"], "ok")
        self.assertFalse(h["final_test_executed"])
        self.assertIn("Past posts suggest", h["disclaimer"])

        cfg = get_public_config()
        self.assertEqual(cfg["budget"]["default_inr"], 1_000_000)
        self.assertNotIn("API_KEY", json.dumps(cfg))

        art = get_artifacts_status()
        self.assertIn("artifacts", art)

        rep = get_report_content("final_report")
        self.assertTrue(rep["present"])
        with self.assertRaises(KeyError):
            get_report_content("../../.env")

    def test_plan_brief_chat_explain_approve_and_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            approvals_path = Path(tmp) / "approvals.jsonl"
            usage_path = Path(tmp) / "usage.jsonl"

            parsed = parse_brief_action("Launch laptop. Budget Rs 8,00,000. Balanced.", persist_log=False)
            self.assertEqual(parsed["parsed_brief"]["limits"]["budget_inr"], 800_000)

            plan = build_plan_action(_cands(), budget_inr=800_000, profile_name="Balanced", solver_fn=_exact_solver)
            self.assertEqual(plan["status"], "optimal")
            self.assertLessEqual(plan["total_spend_inr"], 800_000)

            exp = explain_disagreements_action(plan, persist_log=False)
            self.assertIsInstance(exp["explanation"], str)

            chat = chat_action(
                "Cut budget to 6,00,000",
                candidates=_cands(),
                current_plan=plan,
                current_budget_inr=800_000,
                current_profile="Balanced",
                solver_fn=_exact_solver,
                persist_log=False,
            )
            self.assertTrue(chat["plan_changed"])
            self.assertEqual(chat["budget_inr"], 600_000)

            app_res = approve_plan_action(chat["plan"], approvals_path=approvals_path)
            self.assertTrue(app_res["approved"])
            self.assertTrue(approvals_path.exists())

            with self.assertRaises(ValueError):
                approve_plan_action({"status": "infeasible"}, approvals_path=approvals_path)

            empty_usage = get_usage_logs(log_path=usage_path)
            self.assertEqual(empty_usage["count"], 0)


if __name__ == "__main__":
    unittest.main()
