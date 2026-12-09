PY ?= python3
VENV ?= .venv
BIN = $(VENV)/bin

.PHONY: install check lint test test-spark bench clean

install:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev,spark]"

lint:
	$(BIN)/ruff check src tests benchmarks

test:
	$(BIN)/pytest -q -m "not spark"

test-spark:
	$(BIN)/pytest -q -m spark

check: lint
	$(BIN)/pytest -q

# scaling benchmark on synthetic runs: local (1..N processes) vs Spark (local[N])
bench:
	$(BIN)/python benchmarks/scaling.py --out benchmarks/results.csv

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache spark-warehouse
