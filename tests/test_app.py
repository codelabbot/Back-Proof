"""Headless UI tests for app/streamlit_app.py using st.testing.v1.AppTest."""

from __future__ import annotations

import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.copilot import CopilotConfig

_APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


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


def _test_candidates() -> list[dict]:
    return [
        {"channel_id": "A", "followers": 100_000, "brief_fit_similarity": 0.7, "posts_prev_28d": 6, "usual_views": 80_000, "quantile_zs": [-0.2, 0.0, 0.2], "publish_probs_ge": [0.9, 0.8, 0.6], "trend_score": 0.5, "trust_score": 95.0},
        {"channel_id": "B", "followers": 120_000, "brief_fit_similarity": 0.6, "posts_prev_28d": 5, "usual_views": 70_000, "quantile_zs": [-0.3, 0.0, 0.2], "publish_probs_ge": [0.9, 0.75, 0.5], "trend_score": 0.2, "trust_score": 45.0},
        {"channel_id": "C", "followers": 30_000, "brief_fit_similarity": 0.6, "posts_prev_28d": 7, "usual_views": 25_000, "quantile_zs": [-0.1, 0.0, 0.1], "publish_probs_ge": [0.95, 0.9, 0.8], "trend_score": 0.6, "trust_score": 92.0},
        {"channel_id": "D", "followers": 250_000, "brief_fit_similarity": 0.55, "posts_prev_28d": 5, "usual_views": 130_000, "quantile_zs": [-0.2, 0.0, 0.2], "publish_probs_ge": [0.9, 0.7, 0.5], "trend_score": 0.3, "trust_score": 90.0},
        {"channel_id": "LOW_FIT", "followers": 50_000, "brief_fit_similarity": 0.05, "posts_prev_28d": 6, "usual_views": 40_000, "quantile_zs": [0.0, 0.0, 0.0], "publish_probs_ge": [0.9, 0.7, 0.5]},
    ]


class TestStreamlitApp(unittest.TestCase):
    def test_empty_state_shows_honest_warning_and_unapproved(self) -> None:
        at = AppTest.from_file(_APP_PATH, default_timeout=10).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("No candidate creator pool" in w.value for w in at.warning))
        self.assertFalse(at.session_state["bp_approved"])

    def test_plan_render_approve_and_chat_budget_cut_resets_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            temp_cfg = CopilotConfig(
                cost_per_1k_input_tokens_usd=None,
                cost_per_1k_output_tokens_usd=None,
                usage_log_jsonl=Path(tmp) / "usage.jsonl",
                approvals_log_jsonl=Path(tmp) / "approvals.jsonl",
            )
            with patch("app.ui_helpers.load_copilot_config", return_value=temp_cfg):
                at = AppTest.from_file(_APP_PATH, default_timeout=10)
                at.session_state["bp_candidates"] = _test_candidates()
                at.session_state["bp_solver_override"] = _exact_solver
                at.run()
                self.assertFalse(at.exception)
                self.assertIsNotNone(at.session_state["bp_plan"])
                self.assertEqual(at.session_state["bp_plan"]["status"], "optimal")
                self.assertFalse(at.session_state["bp_approved"])

                # Click Approve plan button on Planner page
                at.button(key="bp_approve_btn").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(at.session_state["bp_approved"])
                self.assertTrue(temp_cfg.approvals_log_jsonl.exists())

                # Switch to Disagreements & chat page and test chat command "Cut budget to 6,00,000"
                at.switch_page("app_pages/copilot_page.py").run()
                self.assertFalse(at.exception)
                at.chat_input(key="bp_chat_input").set_value("Cut budget to 6,00,000").run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["bp_budget"], 600_000)
                self.assertLessEqual(at.session_state["bp_plan"]["total_spend_inr"], 600_000)
                self.assertFalse(at.session_state["bp_approved"])

                # Switch to Data & model health and Report & demo pages to verify zero exceptions
                at.switch_page("app_pages/health_page.py").run()
                self.assertFalse(at.exception)
                at.switch_page("app_pages/docs_page.py").run()
                self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
