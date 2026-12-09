# Changelog

## 0.1.0 (2026-12-09)

First build, milestones M0 to M4 plus parts of M5.

- **M0 Skeleton.** uv project, Makefile, ruff, pyright, import-linter contracts, socket-blocked pytest, typed settings, SQLite metadata store with migrations, job queue, CLI, CI workflow.
- **M1 Data.** Dataset schemas with event and knowledge times; content-addressed Parquet snapshots; ingest validation with flags; data cards; point-in-time panel API with access scopes; as-of price adjustment; nine synthetic world generators; Binance and Yahoo adapters.
- **M2 Backtest engine.** Declarative specs; six built-in signals; five portfolio rules; execution lag, participation cap, commission, spread, square-root impact, borrow and financing; exact accounting; metrics; capacity estimate.
- **M3 Statistics.** HAC inference, stationary bootstrap with automatic block length, Sharpe-ratio inference, probabilistic and deflated Sharpe, reality check and SPA, FDR procedures, probability of backtest overfitting, walk-forward and purged splitters, power estimation.
- **M4 Research record.** Hypothesis registry with frozen registration; append-only trial ledger; lockbox with single-use holdout tokens; robustness runner; verdict rules; report renderer; full lifecycle from the CLI.
- **M5 (statistics half).** Proper scoring rules, calibration diagnostics, Diebold-Mariano, Clark-West, Giacomini-White, model confidence set.
