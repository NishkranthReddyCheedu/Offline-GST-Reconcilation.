# One-command setup: `make setup`. Everything after setup runs offline.
# Linux/macOS (or WSL on Windows). Requires Python 3.11-3.13.

PYTHON ?= $(shell command -v python3.12 || command -v python3.11 || command -v python3.13 || command -v python3)
VENV   := .venv
BIN    := $(VENV)/bin
PY     := $(BIN)/python

.DEFAULT_GOAL := help
.PHONY: help setup system-deps venv install model db matcher app retrain benchmark lock lint format \
        test test-all offline-test coverage clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-14s %s\n",$$1,$$2}'

setup: system-deps install model db matcher  ## Install everything and download the model (needs network once)
	@$(BIN)/gst-recon doctor
	@echo "Setup complete. From now on the tool runs offline."

system-deps:  ## Install Tesseract OCR if missing (apt or brew)
	@bash scripts/install_system_deps.sh

$(PY):
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --quiet --upgrade pip

venv: $(PY)

install: venv  ## Install pinned Python dependencies + this package (editable)
	$(PY) -m pip install --quiet -r requirements.lock
	$(PY) -m pip install --quiet --no-deps -e .
	@test -d .git && $(BIN)/pre-commit install >/dev/null || true

model: install  ## Download the GGUF model once and verify its SHA-256
	$(PY) scripts/download_model.py

db: install  ## Create the SQLite database
	$(BIN)/gst-recon db init

matcher: install  ## Train the GSTR-2B pair classifier on synthetic data (seconds, offline)
	$(BIN)/gst-recon train-matcher

app: install  ## Start the review UI on http://localhost:8501
	$(BIN)/gst-recon app

retrain: install  ## Learn from review corrections (matcher + field-correction export)
	$(BIN)/gst-recon retrain

benchmark: install  ## Full benchmark on the synthetic set -> reports/ (about 80 min on 1 core)
	$(BIN)/gst-recon benchmark --out reports

lock: venv  ## Regenerate requirements.lock from the exact pins in pyproject.toml
	$(PY) scripts/lock.py

lint:  ## Ruff lint + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Auto-format with ruff
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test:  ## Fast tests (no model, no slow)
	$(BIN)/pytest -m "not slow and not model"

test-all:  ## All tests, including the model and slow ones
	$(BIN)/pytest

offline-test:  ## Full pipeline with sockets blocked; fails on any network call
	$(BIN)/pytest tests/integration/test_offline.py -v

coverage:  ## Tests with coverage report
	$(BIN)/pytest -m "not slow and not model" --cov --cov-report=term-missing

clean:  ## Remove caches (keeps data/ and models/)
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
