.DEFAULT_GOAL := help
PYTHON ?= python
CONFIG ?= configs/default.yaml
IMAGE ?= vdetect

.PHONY: help install install-train lint format typecheck test test-tf check \
        manifest features train evaluate docker-build clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "%-14s %s\n", $$1, $$2}'

install:  ## Editable install with video + dev extras and git hooks
	$(PYTHON) -m pip install -e ".[video,dev]"
	pre-commit install

install-train:  ## Add TensorFlow (train extra)
	$(PYTHON) -m pip install -e ".[video,train,dev]"

lint:  ## Ruff lint and format check
	ruff check .
	ruff format --check .

format:  ## Apply ruff fixes and formatting
	ruff check --fix .
	ruff format .

typecheck:  ## Mypy on src/
	mypy

test:  ## Tests with coverage gate (TensorFlow tests skip if TF is absent)
	pytest --cov --cov-report=term-missing --cov-fail-under=80

test-tf:  ## TensorFlow model tests only
	pytest -m tf -v

check: lint typecheck test  ## Everything CI runs except the tf job

manifest:  ## Build data/manifest.csv
	vdetect manifest --config $(CONFIG)

features:  ## Cache VGG16 fc2 features
	vdetect extract-features --config $(CONFIG)

train:  ## Train the classifier and write predictions
	vdetect train --config $(CONFIG)

evaluate:  ## Validation-selected threshold, test metrics
	vdetect evaluate outputs/predictions.csv --output outputs/evaluation.json

docker-build:  ## Build the CPU Docker image
	docker build -t $(IMAGE) .

clean:  ## Remove caches and build artifacts
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
