RUN := uv run python -m
RAW := data/raw

.PHONY: help setup data train export serve bench replay lint fmt typecheck test check

help:
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup: ## install all extras and dev tools
	uv sync --all-extras

$(RAW)/train_transaction.csv:
	uvx kaggle competitions download -c ieee-fraud-detection -p $(RAW)
	unzip -o -q $(RAW)/ieee-fraud-detection.zip -d $(RAW)

data: $(RAW)/train_transaction.csv ## download IEEE-CIS and convert to Parquet with splits
	$(RUN) fraudrisk.data

train: ## build features, train baselines and LightGBM, fit calibrator
	$(RUN) fraudrisk.features
	$(RUN) fraudrisk.train

export: ## export the model to ONNX and run parity checks
	$(RUN) fraudrisk.export

serve: ## run the scoring API on :8000
	uv run uvicorn fraudrisk.serve:app --port 8000

bench: ## latency at stepped request rates against the running API
	$(RUN) fraudrisk.replay --mode bench

replay: ## replay later months through the API and build drift reports
	$(RUN) fraudrisk.replay --mode drift
	$(RUN) fraudrisk.monitor

lint: ## ruff lint and format check
	uv run ruff check .
	uv run ruff format --check .

fmt: ## apply ruff formatting and safe fixes
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## mypy on src
	uv run mypy src

test: ## run tests
	uv run pytest

check: lint typecheck test ## everything CI runs
