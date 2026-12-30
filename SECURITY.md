# Security Policy

## Reporting a Vulnerability
If you discover a security issue, secret leak, or auth/isolation bug in **BackProof**, please **do not** open a public issue with sensitive details. Report it privately through GitHub Security Advisories on this repository or contact the repository maintainer directly.

## Secret & Data Handling Rules
- **Server-side secrets only**: API keys (`YOUTUBE_API_KEY`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_API_BASE_URL`) live exclusively in server-side `.env` (git-ignored). Never expose secrets via `NEXT_PUBLIC_*` environment variables, configs, tests, logs, or docs.
- **No raw YouTube data in Git**: Cached API responses and collected datasets reside under `data/raw/` (git-ignored) and are purged or refreshed within **30 days** (`youtube_collection.max_cache_age_days` in `config.yaml`).
- **Authentication & storage**: User passwords are hashed with `hashlib.scrypt` using a unique 16-byte random salt per user. Session tokens are 32-byte random values stored solely as SHA-256 hashes in SQLite (`data/raw/backproof.db`, git-ignored). Saved plans are strictly scoped by authenticated `user_id`.
- **LLM safety**: Copilot explanations enforce placeholder-only output (rejecting raw digits and spelled-out numeric quantities). All financial and optimization math executes strictly in Python (`src/planner.py`).
- **Human-in-the-loop spend gate**: No spend is executed automatically; every edit to a brief, budget, or risk profile resets approval.
