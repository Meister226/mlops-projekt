SHELL := /bin/sh
UV := $(shell command -v uv 2>/dev/null)
RUN := $(if $(UV),uv run,)

KATALOGI := src/ tests/

.PHONY: install data lint format test tune train serve clean all

install:
	@if [ -n "$(UV)" ]; then \
		uv sync; \
	else \
		python -m pip install --upgrade pip && pip install -r requirements-ci.txt; \
	fi

data:
	$(RUN) dvc pull

lint:
	$(RUN) ruff check $(KATALOGI)

format:
	$(RUN) ruff format $(KATALOGI)
	$(RUN) ruff check --fix $(KATALOGI)

test:
	$(RUN) pytest tests/ -v

tune:
	$(RUN) python -m src.mlops_projekt.tune

train:
	$(RUN) python -m src.mlops_projekt.train

serve:
	$(RUN) uvicorn src.mlops_projekt.api:app --host 127.0.0.1 --port 8000 --reload

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +

export-model:
	$(RUN) python -m src.mlops_projekt.export_model

all: lint test