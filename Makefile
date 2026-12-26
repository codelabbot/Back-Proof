PYTHON ?= python
PYTEST ?= $(PYTHON) -m pytest
UVICORN ?= $(PYTHON) -m uvicorn
NPM ?= npm

.PHONY: help install install-web test test-final reproduce api web clean

help:
	@$(PYTHON) -c "print('Targets: install, install-web, test, reproduce, api, web, clean (test-final requires CONFIRM_FINAL=1)')"

install:
	$(PYTHON) -m pip install -r requirements.txt

install-web:
	$(NPM) --prefix web install

# Runs unit/integration tests while excluding final evaluation tests (Rule 6).
test:
	$(PYTEST) -m "not final"

# Final test must NEVER run unless explicitly requested by the user (Rule 6).
test-final:
	@$(PYTHON) -c "import sys; sys.exit(0 if '$(CONFIRM_FINAL)' == '1' else 'Blocked by Rule 6: final test requires explicit user approval (CONFIRM_FINAL=1).')"
	$(PYTEST) -m final

# Rebuilds main non-final results and reports from saved models/artifacts (never runs final test).
reproduce:
	$(PYTHON) -m src.reproduce

# Starts the FastAPI backend (server-side .env only; no Streamlit).
api:
	$(UVICORN) api.main:app --reload --port 8000

# Starts the Next.js web frontend.
web:
	$(NPM) --prefix web run dev

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for pat in ('**/__pycache__', '.pytest_cache') for p in pathlib.Path('.').glob(pat)]"
