CACHE_USER := $(shell id -un)
ifndef CACHE_BASE
CACHE_BASE := $(shell if [ -d /goinfre ] && [ -w /goinfre ]; then echo /goinfre/$(CACHE_USER)/call_me_maybe; else echo /tmp/$(CACHE_USER)/call_me_maybe; fi)
endif

export HF_HOME ?= $(CACHE_BASE)/hf_cache
export UV_CACHE_DIR ?= $(CACHE_BASE)/uv_cache
export UV_PROJECT_ENVIRONMENT ?= $(CACHE_BASE)/venv

UV := $(shell command -v uv 2>/dev/null || echo $(UV_PROJECT_ENVIRONMENT)/bin/uv)

.PHONY: install run debug clean fclean lint lint-strict test

install:
	$(UV) sync

run:
	$(UV) run python -m src

debug:
	$(UV) run python -m pdb -m src

clean:
	rm -rf __pycache__ .mypy_cache .pytest_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

fclean: clean
	rm -rf .venv $(UV_PROJECT_ENVIRONMENT)

lint:
	$(UV) run flake8 .
	$(UV) run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	$(UV) run flake8 .
	$(UV) run mypy . --strict

test:
	$(UV) run pytest
