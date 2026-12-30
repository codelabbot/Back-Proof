## Summary
<!-- Briefly describe what changed and why. -->

## Type of Change
- [ ] Feature (`src/`, `api/`, or `web/`)
- [ ] Bug fix / leakage fix
- [ ] Tests
- [ ] Documentation / CI / config

## BackProof Checklist
- [ ] **Rule 1 (Temporal cutoff)**: No future data leakage; historical features use `src.split.history()`.
- [ ] **Rule 2 (No fabrication)**: No invented data, channel IDs, benchmarks, or dates.
- [ ] **Rule 3 (Config)**: Seeds and dates live in `config.yaml`.
- [ ] **Rule 4 (Secrets)**: No `.env`, API keys, raw YouTube data, or `NEXT_PUBLIC_*` secrets committed.
- [ ] **Rule 5 (Tests)**: Added/updated tests and ran `pytest -m "not final" -v`.
- [ ] **Rule 6 (Final test)**: Confirmed final evaluation (`pytest -m final`) was **NOT** run.
- [ ] **Rule 7 (Declarations)**: Updated `DECLARATIONS.md` if dependencies, models, datasets, or AI tools changed.
- [ ] Web check passed (if `web/` touched): `npm --prefix web run typecheck && npm --prefix web run build`.
