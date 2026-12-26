"""Unit tests for src/copilot.py (compatible with unittest and pytest)."""

from __future__ import annotations

import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path

from src.copilot import (
    CopilotConfig,
    LLMCallResult,
    NumberGuardError,
    answer_why_not_creator,
    explain_disagreements,
    handle_chat_message,
    log_usage_entry,
    parse_brief_to_json,
    validate_and_fill_placeholders,
)
from src.planner import PlannerConfig, ProfileWeights, optimize_plan


class _FakeCopilotClient:
    model_name = "fake-copilot-v1"

    def __init__(self, reply_text: str, prompt_tokens: int = 100, completion_tokens: int = 40) -> None:
        self._reply_text = reply_text
        self._pt = prompt_tokens
        self._ct = completion_tokens

    def complete(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        return LLMCallResult(
            text=self._reply_text,
            model_name=self.model_name,
            prompt_tokens=self._pt,
            completion_tokens=self._ct,
            total_tokens=self._pt + self._ct,
            latency_ms=12.5,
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


def _make_planner_cfg() -> PlannerConfig:
    return PlannerConfig(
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


def _sample_cands() -> list[dict]:
    return [
        {"channel_id": "A", "followers": 100_000, "brief_fit_similarity": 0.7, "posts_prev_28d": 6, "usual_views": 80_000, "quantile_zs": [-0.2, 0.0, 0.2], "publish_probs_ge": [0.9, 0.8, 0.6], "trend_score": 0.5, "trust_score": 95.0},
        {"channel_id": "B", "followers": 120_000, "brief_fit_similarity": 0.6, "posts_prev_28d": 5, "usual_views": 70_000, "quantile_zs": [-0.3, 0.0, 0.2], "publish_probs_ge": [0.9, 0.75, 0.5], "trend_score": 0.2, "trust_score": 40.0},
        {"channel_id": "C", "followers": 30_000, "brief_fit_similarity": 0.6, "posts_prev_28d": 7, "usual_views": 25_000, "quantile_zs": [-0.1, 0.0, 0.1], "publish_probs_ge": [0.95, 0.9, 0.8], "trend_score": 0.6, "trust_score": 92.0},
        {"channel_id": "D", "followers": 250_000, "brief_fit_similarity": 0.55, "posts_prev_28d": 5, "usual_views": 130_000, "quantile_zs": [-0.2, 0.0, 0.2], "publish_probs_ge": [0.9, 0.7, 0.5], "trend_score": 0.3, "trust_score": 90.0},
        {"channel_id": "E", "followers": 8_000, "brief_fit_similarity": 0.5, "posts_prev_28d": 8, "usual_views": 9_000, "quantile_zs": [-0.1, 0.0, 0.1], "publish_probs_ge": [0.95, 0.85, 0.75], "trend_score": 0.1, "trust_score": 98.0},
        {"channel_id": "LOW_FIT", "followers": 50_000, "brief_fit_similarity": 0.05, "posts_prev_28d": 6, "usual_views": 40_000, "quantile_zs": [0.0, 0.0, 0.0], "publish_probs_ge": [0.9, 0.7, 0.5]},
    ]


class TestNumberGuardAndLogging(unittest.TestCase):
    def test_placeholder_guard_rejects_raw_digits_and_unknown_keys(self) -> None:
        vals = {"creator": "A", "spend": "Rs 80,000"}
        ok = validate_and_fill_placeholders("Selected {{creator}} for {{spend}}.", vals)
        self.assertEqual(ok, "Selected A for Rs 80,000.")

        with self.assertRaises(NumberGuardError):
            validate_and_fill_placeholders("Selected {{creator}} for 50000.", vals)
        with self.assertRaises(NumberGuardError):
            validate_and_fill_placeholders("Expected lift is twenty 5 percent.", vals)
        with self.assertRaises(NumberGuardError):
            validate_and_fill_placeholders("Expected reach is around fifty thousand.", vals)
        with self.assertRaises(NumberGuardError):
            validate_and_fill_placeholders("Selected {{missing_key}}.", vals)

    def test_usage_logging_computes_cost_only_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "usage.jsonl"
            cfg_no_rate = CopilotConfig(None, None, log_path, Path(tmp) / "approvals.jsonl")
            call = LLMCallResult("hi", "m", 1000, 500, 1500, 20.0)
            e1 = log_usage_entry("test", call, cfg_no_rate, persist=True)
            self.assertIsNone(e1["estimated_cost_usd"])

            cfg_rate = CopilotConfig(0.5, 1.5, log_path, Path(tmp) / "approvals.jsonl")
            e2 = log_usage_entry("test", call, cfg_rate, persist=True)
            self.assertAlmostEqual(e2["estimated_cost_usd"], 1.25)
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 2)


class TestCopilotFlows(unittest.TestCase):
    def test_parse_brief_to_json_rejects_hallucinated_numbers(self) -> None:
        cfg = CopilotConfig(None, None, Path("unused.jsonl"), Path("approvals.jsonl"))
        good = _FakeCopilotClient(
            json.dumps({"goals": ["Launch"], "topics": ["tech"], "limits": {"budget_inr": 600000}, "avoid": ["gambling"]})
        )
        parsed, log = parse_brief_to_json("Launch tech product. Budget 6,00,000. Avoid gambling.", cfg, client=good)
        self.assertEqual(parsed["limits"]["budget_inr"], 600000)
        self.assertEqual(log["total_tokens"], 140)

        hallucinated = _FakeCopilotClient(
            json.dumps({"goals": ["Launch"], "topics": ["tech"], "limits": {"budget_inr": 999999}, "avoid": []})
        )
        with self.assertRaises(NumberGuardError):
            parse_brief_to_json("Launch tech product. Budget 6,00,000.", cfg, client=hallucinated)

    def test_explain_disagreements_and_why_not_reject_raw_digits(self) -> None:
        p_cfg = _make_planner_cfg()
        c_cfg = CopilotConfig(None, None, Path("unused.jsonl"), Path("approvals.jsonl"))
        plan = optimize_plan(_sample_cands(), p_cfg, budget_inr=1_000_000, profile_name="Balanced", solver_fn=_exact_solver)

        bad_client = _FakeCopilotClient("LOW_FIT had score 0.05 so rejected.")
        with self.assertRaises(NumberGuardError):
            answer_why_not_creator("LOW_FIT", plan, c_cfg, client=bad_client)

        good_client = _FakeCopilotClient("{{creator}} was excluded at {{stage}}: {{reasons}}")
        ans, _ = answer_why_not_creator("LOW_FIT", plan, c_cfg, client=good_client)
        self.assertIn("LOW_FIT", ans)
        self.assertIn("ineligible", ans)

        exp, _ = explain_disagreements(plan, c_cfg, client=None)
        self.assertIsInstance(exp, str)

    def test_chat_cut_budget_reruns_planner(self) -> None:
        p_cfg = _make_planner_cfg()
        c_cfg = CopilotConfig(None, None, Path("unused.jsonl"), Path("approvals.jsonl"))
        cands = _sample_cands()
        plan = optimize_plan(cands, p_cfg, budget_inr=1_000_000, profile_name="Balanced", solver_fn=_exact_solver)

        res = handle_chat_message(
            "Cut budget to 6,00,000",
            candidates=cands,
            current_plan=plan,
            current_budget_inr=1_000_000,
            current_profile="Balanced",
            planner_cfg=p_cfg,
            copilot_cfg=c_cfg,
            solver_fn=_exact_solver,
        )
        self.assertTrue(res["plan_changed"])
        self.assertEqual(res["budget_inr"], 600_000)
        self.assertLessEqual(res["plan"]["total_spend_inr"], 600_000)
        self.assertIn("Rs 600,000", res["reply"])


if __name__ == "__main__":
    unittest.main()
