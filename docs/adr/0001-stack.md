# 0001 Stack as built

Date: 2026-12-09
Status: accepted

## Context

`docs/02-architecture.md` lists default stack choices and says changing one needs an ADR. Building M0 to M5 in one unattended session, three defaults were replaced by something simpler, and one environment constraint shaped the tooling.

## Decision

1. **Python 3.13, uv, src layout, ruff, pyright, import-linter, pytest + hypothesis + pytest-socket + respx**: as designed.
2. **numpy, scipy, polars, pydantic v2, Typer, Rich**: as designed. pandas appears only inside the Yahoo adapter (it is what `yfinance` returns) and never crosses that boundary.
3. **Parquet through polars instead of DuckDB.** Tables are read with `polars.scan_parquet` and pivoted to dense numpy panels. At the current scale (tens of instruments to about a thousand, daily bars) this is fast and removes a dependency. Files are plain Parquet, so DuckDB can be added later without migrating data.
4. **Standard-library `sqlite3` with forward-only SQL migrations instead of SQLAlchemy Core + Alembic.** Migrations are an ordered list of scripts tracked by `PRAGMA user_version` (`quantlab/metadb.py`). The decisive reason: append-only guarantees for the ledger are written as SQLite triggers, which are clearest as plain SQL and hold for every client of the file.
5. **scikit-learn's histogram gradient boosting** is the planned tree model, not LightGBM/XGBoost, to avoid the OpenMP runtime dependency on macOS. `arch` and `statsmodels` are dependencies and serve as reference implementations in tests; the statistics in `engines/stats` are implemented in-house from the papers.
6. **pyright runs in standard mode on the whole tree and strict mode on `domain` only.** Strict mode on `engines`, `research` and `data` is deferred (tracked in `todo.md`): numpy and polars typing would need many targeted ignores, and the time was better spent on tests.
7. **The `mcp` extra is declared but not installed by `make setup`.** On this machine its dependency `cryptography` had no usable wheel and failed to build. Resolve when M8 starts.

## Alternatives considered

- DuckDB now: no present need; adds an engine to keep in sync with the point-in-time rules.
- SQLAlchemy + Alembic: more machinery than a single-user SQLite file needs; triggers would still be raw SQL.
- LightGBM: faster on large data, but an extra native runtime for no present benefit.

## Consequences

- Fewer moving parts and a `make check` that runs in well under two minutes.
- If datasets grow to intraday bars for thousands of instruments, revisit item 3 (DuckDB or partitioned scans) and the dense-panel design in ADR 0002.
- Schema changes are new entries in `MIGRATIONS`; there is no downgrade path.
