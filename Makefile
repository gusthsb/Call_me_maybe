UV := $(shell command -v uv 2>/dev/null || echo .venv/bin/uv)

.PHONY: install run debug clean lint lint-strict test

install:
	$(UV) sync

run:
	$(UV) run python -m src

debug:
	$(UV) run python -m pdb -m src

clean:
	rm -rf __pycache__ .mypy_cache .pytest_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

lint:
	$(UV) run flake8 .
	$(UV) run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	$(UV) run flake8 .
	$(UV) run mypy . --strict

test:
	$(UV) run pytest
