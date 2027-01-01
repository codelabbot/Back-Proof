"""Unit tests for api/store.py and FastAPI auth/workspace routes."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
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

            # Wrong password rejected
            with self.assertRaises(PermissionError):
                login_user("alice@example.com", "wrongpass", db_path=db)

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


if __name__ == "__main__":
    unittest.main()
