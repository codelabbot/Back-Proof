# Contributing to BackProof

Thank you for contributing to **BackProof** (EnCode 'Spend It Right' hackathon). Please follow these guidelines so every change stays reproducible, leak-free, and honest.

## Development Workflow
1. Fork the repository and create a descriptive feature branch from `main`.
2. Activate the Python virtual environment and install pinned dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   npm --prefix web ci
   ```
3. Make focused, minimal edits following the architecture and rules in [AGENTS.md](./AGENTS.md).
4. Update [DECLARATIONS.md](./DECLARATIONS.md) whenever adding, updating, or removing any model, library, dataset, or AI tool.
5. Run checks before opening a pull request:
   ```powershell
   pytest -m "not final" -v
   npm --prefix web run typecheck
   npm --prefix web run build
   ```
   *(Never run `pytest -m final` or `make test-final` unless explicitly instructed.)*

## Non-Negotiable Rules
1. **Strict temporal cutoff** — no information dated after `prediction_date`. All historical features must go through `src/split.py:history()`.
2. **No fabrication** — never invent datasets, channel IDs, metrics, citations, or dates.
3. **Centralized config & determinism** — seeds and dates live in `config.yaml`.
4. **Server-side secrets only** — never commit `.env` or expose keys via `NEXT_PUBLIC_*`.
5. **Test coverage** — every module in `src/` and `api/` requires matching unit tests in `tests/`.
6. **Protect the final test** — exclude `final` tests from default runs and CI.
7. **Declarations log** — keep `DECLARATIONS.md` accurate and current.
