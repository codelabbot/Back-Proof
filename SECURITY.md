# Security Policy

## Supported Versions
Security fixes are maintained on the `main` branch of this repository.

| Branch / Version | Supported |
| --- | --- |
| `main` (active) | Yes |
| Older snapshots | No |

## Reporting a Vulnerability
If you discover a security vulnerability, exposed secret, authentication bypass, or data-isolation bug in **BackProof**, please **do not** open a public GitHub issue with sensitive details.

1. Report it privately via **GitHub Security Advisories** on this repository (`Security` tab → `Report a vulnerability`), or contact the repository maintainer directly.
2. Include steps to reproduce, the affected file/endpoint, and potential impact.
3. We aim to acknowledge reports promptly and ship a fix on `main` without exposing affected users or keys.

## Implemented Security Controls

### Authentication, Authorization & Isolation
- **Password hashing**: `api/store.py` uses stdlib `hashlib.scrypt` (`n=2^14`, `r=8`, `p=1`, `dklen=32`) with a unique 16-byte random salt per user and constant-time digest comparison via `hmac.compare_digest`.
- **Timing-attack mitigation**: Unknown-email logins execute a dummy `scrypt` verification to equalize response timing and prevent account enumeration.
- **Session tokens**: 32-byte URL-safe random tokens (`secrets.token_urlsafe(32)`) expire after 7 days and are stored solely as **SHA-256 hashes** in SQLite (`data/raw/backproof.db`, git-ignored, WAL mode, `0600` permissions on POSIX). Expired sessions are pruned automatically.
- **Protected endpoints**: `GET /auth/me` and all `/workspace/plans*` routes require a valid `Authorization: Bearer <token>` header. `POST /plan/approve` accepts optional Bearer auth to attribute approvals when signed in, and `POST /reproduce` is open without login.
- **Per-user isolation**: Saved plans are strictly scoped by authenticated `user_id`; cross-user read/delete requests fail cleanly.
- **Rate limiting**: In-memory sliding-window rate limiter protects `/auth/login` and `/auth/register` (default `20` requests / `60s` per client IP; configurable via `BACKPROOF_AUTH_RATE_LIMIT`), returning HTTP `429`.

### API & Web Hardening
- **Strict CORS**: FastAPI restricts methods (`GET`, `POST`, `DELETE`, `OPTIONS`), headers (`Authorization`, `Content-Type`), and allowed origins (`CORS_ORIGINS` env var).
- **Security headers**: Both FastAPI (`api/main.py`) and Next.js (`web/next.config.mjs`) send `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy: camera=(), microphone=(), geolocation=()`. Sensitive API routes (`/auth/*`, `/workspace/*`, `/plan/approve`, `/reproduce`) set `Cache-Control: no-store`. Next.js disables `X-Powered-By`.
- **Input validation & path traversal protection**: Pydantic request schemas enforce max-length and numeric bounds (`api/schemas.py`). Report retrieval (`GET /reports/{name}`) uses an explicit allowlist and rejects path traversal (e.g., `../../.env`).

### Secrets, Data Retention & AI Safety
- **Server-side secrets only**: API keys (`YOUTUBE_API_KEY`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_API_BASE_URL`) live exclusively in server-side `.env` (git-ignored). Never expose secrets via `NEXT_PUBLIC_*` variables, configs, tests, logs, or docs.
- **No raw YouTube data in Git**: Collected datasets and caches live under `data/raw/` (git-ignored) and are purged or refreshed within **30 days** (`youtube_collection.max_cache_age_days` in `config.yaml`).
- **Guarded LLM copilot**: `src/copilot.py` enforces placeholder-only output filled by Python and rejects raw numeric digits and spelled-out numeric quantities outside allowed slots.
- **Human-in-the-loop spend gate**: Plans default to draft; `POST /plan/approve` records explicit approval (and attributes `approved_by_user_id` / `approved_by_email` when a Bearer token is supplied) in the approval log.

### Automated Security Checks
- [`.github/workflows/security.yml`](./.github/workflows/security.yml) runs on every push/PR to `main` and weekly to block committed `.env`/DB/key/raw-data files, scan for leaked secret patterns and `NEXT_PUBLIC_` secret variables, and run `pip-audit` and `npm audit`.
- [`.github/dependabot.yml`](./.github/dependabot.yml) schedules weekly dependency security updates for `pip`, `npm` (`/web`), and `github-actions`.
- Both GitHub Actions workflows run with least-privilege `permissions: contents: read`.
