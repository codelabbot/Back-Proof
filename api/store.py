"""SQLite-backed authentication and per-user persistent workspace store.

Security notes:
- Passwords hashed with stdlib hashlib.scrypt + unique 16-byte random salt.
- Session tokens are 32-byte URL-safe random values; only SHA-256 token hashes
  are stored in SQLite (so leaking the DB never exposes active bearer tokens).
- Constant-time comparisons via hmac.compare_digest.
- Default database path lives under data/raw/backproof.db (git-ignored).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "raw" / "backproof.db"
SESSION_TTL_DAYS = 7
_DUMMY_SALT_HEX = "00" * 16


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def resolve_db_path(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    env_path = os.environ.get("BACKPROOF_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not db_path.exists()
    conn = sqlite3.connect(str(db_path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    if is_new and os.name == "posix":
        try:
            os.chmod(db_path, 0o600)
        except OSError:
            pass
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    path = resolve_db_path(db_path)
    with _connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS saved_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                brief_text TEXT NOT NULL DEFAULT '',
                parsed_brief_json TEXT,
                budget_inr INTEGER NOT NULL,
                profile TEXT NOT NULL,
                candidates_json TEXT NOT NULL DEFAULT '[]',
                plan_json TEXT,
                approved_at_utc TEXT,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                plan_id INTEGER,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (plan_id) REFERENCES saved_plans(id) ON DELETE SET NULL
            );
            """
        )
    return path


def _hash_password(password: str, salt_hex: str) -> str:
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt_hex),
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )
    return derived.hex()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _public_user(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "email": str(row["email"]),
        "name": str(row["name"]),
        "created_at_utc": str(row["created_at_utc"]),
    }


def _prune_expired_sessions(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM sessions WHERE expires_at_utc <= ?", (_utc_now().isoformat(),))


def _create_session(conn: sqlite3.Connection, user_id: int, *, ttl_days: int = SESSION_TTL_DAYS) -> tuple[str, str]:
    _prune_expired_sessions(conn)
    now = _utc_now()
    expires = now + timedelta(days=ttl_days)
    raw_token = secrets.token_urlsafe(32)
    conn.execute(
        "INSERT INTO sessions (token_hash, user_id, created_at_utc, expires_at_utc) VALUES (?, ?, ?, ?)",
        (_hash_token(raw_token), user_id, now.isoformat(), expires.isoformat()),
    )
    return raw_token, expires.isoformat()


def register_user(
    email: str,
    password: str,
    name: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    clean_email = email.strip().lower()
    clean_name = (name.strip() or clean_email.split("@")[0])[:120]
    if "@" not in clean_email or len(clean_email) < 5 or len(clean_email) > 254:
        raise ValueError("Enter a valid email address.")
    if len(password) < 8 or len(password) > 256:
        raise ValueError("Password must be between 8 and 256 characters.")

    path = init_db(db_path)
    salt_hex = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt_hex)
    now_iso = _utc_now().isoformat()

    with _connect(path) as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (email, name, password_salt, password_hash, created_at_utc) VALUES (?, ?, ?, ?, ?)",
                (clean_email, clean_name, salt_hex, pw_hash, now_iso),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("An account with this email already exists.") from exc
        user_id = int(cur.lastrowid)
        token, expires_at = _create_session(conn, user_id)
        row = conn.execute("SELECT id, email, name, created_at_utc FROM users WHERE id = ?", (user_id,)).fetchone()
    return {"token": token, "expires_at_utc": expires_at, "user": _public_user(row)}


def login_user(
    email: str,
    password: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    clean_email = email.strip().lower()
    path = init_db(db_path)
    with _connect(path) as conn:
        row = conn.execute(
            "SELECT id, email, name, password_salt, password_hash, created_at_utc FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
        if row is None:
            # Perform dummy scrypt work to equalize timing and prevent user enumeration
            _hash_password(password, _DUMMY_SALT_HEX)
            raise PermissionError("Invalid email or password.")
        candidate = _hash_password(password, str(row["password_salt"]))
        if not hmac.compare_digest(candidate, str(row["password_hash"])):
            raise PermissionError("Invalid email or password.")
        token, expires_at = _create_session(conn, int(row["id"]))
    return {"token": token, "expires_at_utc": expires_at, "user": _public_user(row)}


def get_user_by_token(
    token: str | None,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    if not token or not token.strip():
        return None
    path = init_db(db_path)
    tok_hash = _hash_token(token.strip())
    now = _utc_now()
    with _connect(path) as conn:
        row = conn.execute(
            """
            SELECT u.id, u.email, u.name, u.created_at_utc, s.expires_at_utc
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (tok_hash,),
        ).fetchone()
        if row is None:
            return None
        expires = datetime.fromisoformat(str(row["expires_at_utc"]))
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires <= now:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (tok_hash,))
            return None
        return _public_user(row)


def logout_token(token: str | None, *, db_path: str | Path | None = None) -> None:
    if not token or not token.strip():
        return
    path = init_db(db_path)
    with _connect(path) as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token.strip()),))


def save_user_plan(
    user_id: int,
    *,
    title: str,
    brief_text: str = "",
    parsed_brief: dict[str, Any] | None = None,
    budget_inr: int,
    profile: str,
    candidates: list[dict[str, Any]] | None = None,
    plan: dict[str, Any] | None = None,
    approved_at_utc: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    path = init_db(db_path)
    now_iso = _utc_now().isoformat()
    clean_title = title.strip() or f"{profile} plan — Rs {int(budget_inr):,}"
    with _connect(path) as conn:
        cur = conn.execute(
            """
            INSERT INTO saved_plans (
                user_id, title, brief_text, parsed_brief_json, budget_inr, profile,
                candidates_json, plan_json, approved_at_utc, created_at_utc, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(user_id),
                clean_title,
                brief_text,
                json.dumps(parsed_brief) if parsed_brief is not None else None,
                int(budget_inr),
                str(profile),
                json.dumps(candidates or []),
                json.dumps(plan) if plan is not None else None,
                approved_at_utc,
                now_iso,
                now_iso,
            ),
        )
        plan_id = int(cur.lastrowid)
    return get_user_plan(user_id, plan_id, db_path=path)  # type: ignore[return-value]


def _deserialize_plan_row(row: sqlite3.Row, *, include_payload: bool = True) -> dict[str, Any]:
    plan_obj = json.loads(row["plan_json"]) if row["plan_json"] else None
    summary = {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "brief_text": str(row["brief_text"]),
        "budget_inr": int(row["budget_inr"]),
        "profile": str(row["profile"]),
        "total_spend_inr": int(plan_obj.get("total_spend_inr", 0)) if isinstance(plan_obj, dict) else 0,
        "status": str(plan_obj.get("status", "draft")) if isinstance(plan_obj, dict) else "draft",
        "approved_at_utc": row["approved_at_utc"],
        "created_at_utc": str(row["created_at_utc"]),
        "updated_at_utc": str(row["updated_at_utc"]),
    }
    if include_payload:
        summary["parsed_brief"] = json.loads(row["parsed_brief_json"]) if row["parsed_brief_json"] else None
        summary["candidates"] = json.loads(row["candidates_json"]) if row["candidates_json"] else []
        summary["plan"] = plan_obj
    return summary


def list_user_plans(user_id: int, *, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    path = init_db(db_path)
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM saved_plans WHERE user_id = ? ORDER BY updated_at_utc DESC, id DESC",
            (int(user_id),),
        ).fetchall()
    return [_deserialize_plan_row(r, include_payload=False) for r in rows]


def get_user_plan(
    user_id: int,
    plan_id: int,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    path = init_db(db_path)
    with _connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM saved_plans WHERE id = ? AND user_id = ?",
            (int(plan_id), int(user_id)),
        ).fetchone()
    return _deserialize_plan_row(row, include_payload=True) if row is not None else None


def delete_user_plan(
    user_id: int,
    plan_id: int,
    *,
    db_path: str | Path | None = None,
) -> bool:
    path = init_db(db_path)
    with _connect(path) as conn:
        cur = conn.execute(
            "DELETE FROM saved_plans WHERE id = ? AND user_id = ?",
            (int(plan_id), int(user_id)),
        )
        return cur.rowcount > 0
