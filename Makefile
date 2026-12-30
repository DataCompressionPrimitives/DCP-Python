-include Makefile.user

# === Find bash for cross-platform compatibility (Git Bash on Windows, /bin/bash on Unix) ===
ifneq ($(wildcard /bin/bash),)
  BASH := /bin/bash
else ifneq ($(wildcard C:/Program Files/Git/bin/bash.exe),)
  BASH := C:/Program Files/Git/bin/bash.exe
else ifneq ($(wildcard C:/Program Files (x86)/Git/bin/bash.exe),)
  BASH := C:/Program Files (x86)/Git/bin/bash.exe
else
  BASH := bash
endif

SHELL := $(BASH)
.SHELLFLAGS := -c

# OS-specific defaults
ifeq ($(OS),Windows_NT)
  PYTHON ?= python
else
  PYTHON ?= python3
endif

# Defaults - overridable in Makefile.user
PYTHON_VERSION ?= 3.14

.DEFAULT_GOAL := help

.PHONY: help \
	pre-check install-deps install clean clean-dist \
	test tests pytest unit-tests \
	precommit format lint \
	build publish publish-test

help: ## Show this help message
	@$(PYTHON) -c "import re; f=open('Makefile').read(); [print('  {:<30s} {}'.format(m.group(1), m.group(2))) for m in re.finditer(r'^([a-z_-]+):.*?## (.+)', f, re.M)]"

pre-check: ## Run pre-checks (Python, pipenv, and any Makefile.user checks)
	@echo "-------------- Running pre-checks --------------"
	@$(PYTHON) --version
	@pipenv --version
	$(user-pre-check)

install-deps: pre-check ## Install all dependencies into pipenv virtualenv
	@echo "-------------- Installing dependencies --------------"
	@pipenv --python $(PYTHON_VERSION)
	@pipenv run pip install -e ".[dev]"
	@pipenv run pre-commit install

install: install-deps ## Install dependencies. Run this first.

clean: ## Remove virtualenv and build artifacts
	@echo "-------------- Cleaning --------------"
	@pipenv --venv >/dev/null 2>&1 && pipenv --rm || echo "No virtualenv to remove."
	@rm -rf dist build *.egg-info .pytest_cache .coverage htmlcov junit_xml_test_report.xml .mypy_cache .ruff_cache

clean-dist: ## Remove build artifacts only (keeps virtualenv)
	@rm -rf dist build *.egg-info

test: tests

tests: pytest ## Run all tests with coverage

pytest: ## Run pytest with branch coverage
	@echo "-------------- Running pytest --------------"
	@pipenv run pytest \
		--junit-xml=junit_xml_test_report.xml \
		--cov-branch \
		--cov=dcp \
		--cov-report=term-missing \
		--cov-report=html \
		dcp/tests

unit-tests: ## Run unit tests only
	@echo "-------------- Running pytest (unit-tests) --------------"
	@pipenv run pytest \
		--junit-xml=junit_xml_test_report.xml \
		--cov-branch \
		--cov=dcp \
		--cov-report=term-missing \
		dcp/tests/unit

format: ## Format and fix code with ruff and pre-commit
	@pipenv run ruff format dcp
	@pipenv run ruff check --fix dcp
	@pipenv run pre-commit run --all-files

lint: ## Check formatting, lint, types and pre-commit hooks
	@echo "-------------- Running lint --------------"
	@pipenv run ruff format --check dcp
	@pipenv run ruff check dcp
	@pipenv run mypy dcp
	@pipenv run pre-commit run --all-files

precommit: ## Run pre-commit checks from .pre-commit-config.yaml
	@pipenv run pre-commit run --all-files

build: clean-dist ## Build wheel and source distribution
	@echo "-------------- Building dcp-python package --------------"
	@pipenv run $(PYTHON) -m build
	@echo "Build artifacts in dist/"

publish-test: build ## Upload to Test PyPI (requires TWINE_* env vars or ~/.pypirc)
	@echo "-------------- Publishing to Test PyPI --------------"
	@pipenv run twine upload --repository testpypi dist/*

publish: build ## Build and upload wheel/sdist to PyPI (requires PYPI_TOKEN)
	@echo "-------------- Publishing to PyPI --------------"
	@pipenv run twine upload --username __token__ --password "$$PYPI_TOKEN" dist/*
