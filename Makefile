.PHONY: setup check fmt test test-stats test-eval test-live chat mcp worker cov manual

UV ?= uv

# FinancialData (extra fdata, ADR 0015) is a local checkout next to this repo. Without it
# the lock cannot be re-resolved, so setup installs from the lock as it stands.
FDATA_EXTRA := $(if $(wildcard ../FinancialData/pyproject.toml),--extra fdata,--frozen)

setup:
	$(UV) sync --extra mcp --extra pdf --extra shiller $(FDATA_EXTRA)
	@echo "setup complete"

fmt:
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

check:
	$(UV) run ruff format --check src tests
	$(UV) run ruff check src tests
	$(UV) run pyright
	$(UV) run lint-imports
	$(UV) run pytest -m "not slow and not live and not eval"

cov:
	$(UV) run pytest -m "not slow and not live and not eval" --cov --cov-report=term-missing:skip-covered

test-stats:
	$(UV) run pytest -m slow tests

test-eval:
	$(UV) run pytest -m eval tests/eval

test-live:
	$(UV) run pytest -m live tests/live --force-enable-socket

chat:
	$(UV) run quantlab chat

mcp:
	$(UV) run quantlab mcp

worker:
	$(UV) run quantlab worker

manual:
	python3 docs/site/build.py
