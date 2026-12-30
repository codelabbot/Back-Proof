"""Unit tests for api/store.py and FastAPI auth/workspace routes."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import _reset_rate_limits, app
from api.service import approve_plan_action as real_approve_plan_action
from api.store import (
    delete_user_plan,
    get_user_by_token,
    get_user_plan,
    list_user_plans,
    login_user,
    logout_token,
    register_user,
    save_user_plan,
)


class TestSQLiteAuthStore(unittest.TestCase):
    def test_register_login_logout_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            reg1 = register_user("alice@example.com", "strongpass123", "Alice", db_path=db)
            self.assertEqual(reg1["user"]["email"], "alice@example.com")
            self.assertIsNotNone(get_user_by_token(reg1["token"], db_path=db))

            # Duplicate email rejected
            with self.assertRaises(ValueError):
                register_user("alice@example.com", "anotherpass", "Alice2", db_path=db)

            # Wrong password and unknown email raise identical message
            with self.assertRaises(PermissionError) as wrong_pw:
                login_user("alice@example.com", "wrongpass", db_path=db)
            with self.assertRaises(PermissionError) as unknown_email:
                login_user("nobody@example.com", "wrongpass", db_path=db)
            self.assertEqual(str(wrong_pw.exception), str(unknown_email.exception))

            # Correct login succeeds
            log1 = login_user("alice@example.com", "strongpass123", db_path=db)
            self.assertNotEqual(log1["token"], reg1["token"])

            # Save plan for Alice, confirm Bob cannot read/delete it
            reg2 = register_user("bob@example.com", "bobpass1234", "Bob", db_path=db)
            saved = save_user_plan(
                reg1["user"]["id"],
                title="Laptop launch",
                brief_text="Budget 10L",
                budget_inr=1_000_000,
                profile="Balanced",
                candidates=[{"channel_id": "UC1"}],
                plan={"status": "optimal", "total_spend_inr": 400_000},
                db_path=db,
            )
            self.assertEqual(len(list_user_plans(reg1["user"]["id"], db_path=db)), 1)
            self.assertEqual(len(list_user_plans(reg2["user"]["id"], db_path=db)), 0)
            self.assertIsNone(get_user_plan(reg2["user"]["id"], saved["id"], db_path=db))
            self.assertFalse(delete_user_plan(reg2["user"]["id"], saved["id"], db_path=db))
            self.assertTrue(delete_user_plan(reg1["user"]["id"], saved["id"], db_path=db))

            # Logout revokes token
            logout_token(reg1["token"], db_path=db)
            self.assertIsNone(get_user_by_token(reg1["token"], db_path=db))


class TestFastAPIAuthRoutes(unittest.TestCase):
    def test_auth_and_workspace_http_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "api_test.db")
            prev = os.environ.get("BACKPROOF_DB_PATH")
            os.environ["BACKPROOF_DB_PATH"] = db
            try:
                client = TestClient(app)

                # Unauthenticated workspace rejected
                self.assertEqual(client.get("/workspace/plans").status_code, 401)
                self.assertEqual(client.get("/auth/me").status_code, 401)

                r = client.post(
                    "/auth/register",
                    json={"email": "demo@example.com", "password": "password123", "name": "Demo"},
                )
                self.assertEqual(r.status_code, 200)
                token = r.json()["token"]
                headers = {"Authorization": f"Bearer {token}"}

                me = client.get("/auth/me", headers=headers)
                self.assertEqual(me.status_code, 200)
                self.assertEqual(me.json()["user"]["name"], "Demo")

                sp = client.post(
                    "/workspace/plans",
                    headers=headers,
                    json={
                        "title": "Q1 Launch",
                        "brief_text": "Tech creators",
                        "budget_inr": 600_000,
                        "profile": "Cautious",
                        "candidates": [],
                        "plan": {"status": "optimal", "total_spend_inr": 500_000},
                    },
                )
                self.assertEqual(sp.status_code, 200)
                plan_id = sp.json()["saved"]["id"]

                listed = client.get("/workspace/plans", headers=headers)
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(len(listed.json()["plans"]), 1)

                fetched = client.get(f"/workspace/plans/{plan_id}", headers=headers)
                self.assertEqual(fetched.status_code, 200)
                self.assertEqual(fetched.json()["saved"]["title"], "Q1 Launch")

                deleted = client.delete(f"/workspace/plans/{plan_id}", headers=headers)
                self.assertEqual(deleted.status_code, 200)
                self.assertEqual(client.get("/workspace/plans", headers=headers).json()["plans"], [])

                client.post("/auth/logout", headers=headers)
                self.assertEqual(client.get("/auth/me", headers=headers).status_code, 401)
            finally:
                if prev is None:
                    os.environ.pop("BACKPROOF_DB_PATH", None)
                else:
                    os.environ["BACKPROOF_DB_PATH"] = prev


    def test_protected_endpoints_headers_and_rate_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "sec_test.db")
            approvals = Path(tmp) / "approved.jsonl"
            prev_db = os.environ.get("BACKPROOF_DB_PATH")
            prev_rl = os.environ.get("BACKPROOF_AUTH_RATE_LIMIT")
            os.environ["BACKPROOF_DB_PATH"] = db
            os.environ["BACKPROOF_AUTH_RATE_LIMIT"] = "20"
            _reset_rate_limits()
            try:
                client = TestClient(app)

                # Security headers present on public route
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(health.headers.get("X-Frame-Options"), "DENY")
                self.assertEqual(health.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin")
                self.assertIn("camera=()", health.headers.get("Permissions-Policy", ""))

                # /plan/approve works without login (optional attribution)
                sample_plan = {
                    "status": "optimal",
                    "profile": "Balanced",
                    "budget_inr": 500000,
                    "total_spend_inr": 400000,
                    "selected": [],
                }
                with patch(
                    "api.main.approve_plan_action",
                    side_effect=lambda plan, approved_by=None: real_approve_plan_action(
                        plan, approved_by=approved_by, approvals_path=approvals
                    ),
                ):
                    anon_ok = client.post("/plan/approve", json={"plan": sample_plan})
                self.assertEqual(anon_ok.status_code, 200)
                self.assertIsNone(anon_ok.json()["record"]["approved_by_email"])
                self.assertEqual(anon_ok.headers.get("Cache-Control"), "no-store")

                # /reproduce works without login
                with patch("api.main.run_reproduce_action", return_value={"status": "ok"}):
                    rep_ok = client.post("/reproduce")
                self.assertEqual(rep_ok.status_code, 200)

                # Register and verify optional attribution when signed in
                r = client.post(
                    "/auth/register",
                    json={"email": "approver@example.com", "password": "password123", "name": "Approver"},
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.headers.get("Cache-Control"), "no-store")
                headers = {"Authorization": f"Bearer {r.json()['token']}"}

                with patch(
                    "api.main.approve_plan_action",
                    side_effect=lambda plan, approved_by=None: real_approve_plan_action(
                        plan, approved_by=approved_by, approvals_path=approvals
                    ),
                ):
                    ok = client.post("/plan/approve", headers=headers, json={"plan": sample_plan})
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.json()["record"]["approved_by_email"], "approver@example.com")
                self.assertEqual(ok.headers.get("Cache-Control"), "no-store")
                self.assertTrue(approvals.exists())

                # Rate limit returns 429 once threshold exceeded
                os.environ["BACKPROOF_AUTH_RATE_LIMIT"] = "2"
                _reset_rate_limits()
                self.assertEqual(client.post("/auth/login", json={"email": "x@example.com", "password": "bad"}).status_code, 401)
                self.assertEqual(client.post("/auth/login", json={"email": "x@example.com", "password": "bad"}).status_code, 401)
                self.assertEqual(client.post("/auth/login", json={"email": "x@example.com", "password": "bad"}).status_code, 429)
            finally:
                _reset_rate_limits()
                if prev_db is None:
                    os.environ.pop("BACKPROOF_DB_PATH", None)
                else:
                    os.environ["BACKPROOF_DB_PATH"] = prev_db
                if prev_rl is None:
                    os.environ.pop("BACKPROOF_AUTH_RATE_LIMIT", None)
                else:
                    os.environ["BACKPROOF_AUTH_RATE_LIMIT"] = prev_rl


if __name__ == "__main__":
    unittest.main()
