PYTHON ?= python
PYTEST ?= $(PYTHON) -m pytest
STREAMLIT ?= $(PYTHON) -m streamlit

.PHONY: help install test test-final reproduce app clean

help:
	@$(PYTHON) -c "print('Targets: install, test, reproduce, app, clean (test-final requires explicit CONFIRM_FINAL=1)')"

install:
	$(PYTHON) -m pip install -r requirements.txt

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

app:
	$(STREAMLIT) run app/streamlit_app.py

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for pat in ('**/__pycache__', '.pytest_cache') for p in pathlib.Path('.').glob(pat)]"
