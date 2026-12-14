.PHONY: setup check fmt test test-stats test-eval test-live chat mcp worker cov manual

UV ?= uv

setup:
	$(UV) sync --extra yahoo --extra mcp --extra pdf --extra shiller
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
