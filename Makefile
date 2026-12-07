PYTHON ?= .venv/bin/python
BIN := $(dir $(PYTHON))

.PHONY: install test lint format data features fraud tune underwriting simulator compare dashboard dashboard-data deploy notebooks all

install:
	python3 -m venv .venv
	$(BIN)pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

lint:
	$(BIN)ruff check src tests app.py hosting
	$(BIN)ruff format --check src tests app.py hosting

format:
	$(BIN)ruff check --fix src tests app.py hosting
	$(BIN)ruff format src tests app.py hosting

# ---- Fraud model on the transactions data ----
data:
	$(BIN)fraud-prepare-data

features: data
	$(BIN)fraud-build-features

fraud: features
	$(BIN)fraud-baselines
	$(BIN)fraud-train
	$(BIN)fraud-evaluate

# Optional and slow: writes artifacts/best_params.json, which fraud-train then uses.
tune: features
	$(BIN)fraud-tune

# ---- Underwriting model and credit policy simulator (simulated applicants) ----
underwriting:
	$(BIN)underwriting-simulate
	$(BIN)underwriting-train

simulator: underwriting
	$(BIN)credit-simulator

# Underwriting models compared in AUC and NPV on 5 simulated portfolios, with linear and
# with nonlinear risk (~5 min).
compare:
	$(BIN)underwriting-model-comparison

# Interactive credit policy dashboard in the browser. Builds the scored applicants if needed.
dashboard:
	$(BIN)streamlit run app.py

# Refresh the scored applicants bundled with the dashboard (after the underwriting models change).
dashboard-data: underwriting
	$(PYTHON) -c "from pathlib import Path; from card_risk.config import load_config; \
	from card_risk.simulator.explorer import save_dashboard_population; \
	save_dashboard_population(load_config(), Path('app_assets/scored_applications.parquet'))"

# Run the latest pushed commit of main on the live server behind simulator.danieljvera.com
# (see hosting/aws/README.md).
deploy:
	hosting/aws/simulator.sh deploy

notebooks:
	$(BIN)jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

all: fraud simulator compare notebooks
