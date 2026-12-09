# quantlab: roadmap, status and next steps

Last updated: 2026-12-09 (first build session, unattended).

Related: decisions in [`docs/adr/`](docs/adr), working notes in [`docs/memory.md`](docs/memory.md), history in [`CHANGELOG.md`](CHANGELOG.md), the design in [`docs/`](docs).

## Status at a glance

| Milestone | State | Notes |
|---|---|---|
| M0 Skeleton | Done | `make check` green; boundary and socket guards tested |
| M1 Data layer and synthetic worlds | Done | Point-in-time panel API, snapshots, validation, 9 synthetic worlds, Binance + Yahoo adapters |
| M2 Backtest engine | Done | Known-answer, invariant, perturbation, leak-canary, survivorship tests; 1,000 x 6,300 backtest in about 2 s |
| M3 Statistics library | Done | 200 fast tests and 63 calibration/power tests pass (`make test-stats`, about 2 minutes); measured limitations listed in `docs/memory.md` |
| M4 Research record | Done | Both end-to-end known-truth tests pass; full lifecycle from the CLI |
| M5 Forecast evaluation and models | Partly | Scoring rules, calibration diagnostics and comparison tests done; walk-forward driver and models in flight |
| M6 Agent core and chat | Not started | Needs your choice of model provider and local runtime |
| M7 Knowledge | Not started | Needs your review of the source policy and a reading list |
| M8 MCP server | Not started | `mcp` extra does not install on this machine yet (see ADR 0001) |
| M9 Sandbox and local models | Not started | Docker is present (29.10) |
| M10 Simulation lab | In flight | Engine being built by a background agent; no CLI yet |
| M11 Hardening and reporting | Not started | Markdown reports exist; HTML, backup, browser do not |

## In flight (background work at the time of writing)

- [ ] M5: forecast spec, walk-forward driver, baselines, GARCH, HAR, gradient boosting, model registry, ledgered forecast trials.
- [ ] M10: bootstrap histories, parametric Monte Carlo, scenarios, sweeps, overfitting demonstration.

## Next, in order

1. Review and integrate the in-flight work; run all suites; commit.
2. M5: wire forecast hypotheses into the registry (`kind: forecast`), verdicts and reports; CLI `quantlab forecast`.
3. M10: CLI commands for the simulation tools; record simulation runs in the ledger.
4. Attribution: alpha and beta against the baseline with HAC errors are now in evaluations and reports; attribution against published factor returns still needs a factor dataset.
5. Tool layer: done for the core (16 tools in `quantlab.tools`; holdout requests wait for `quantlab holdout approve`). Still to add: forecast, simulation, knowledge, job and sandbox tools; job-based execution for long runs.
6. M6 to M9 after your answers below.

## Decisions needed from you

- **Holdouts.** H-2026-0001 (crypto momentum) and H-2026-0002 (ETF trend) were evaluated on exploration data only; both are inconclusive, so neither is eligible for the holdout. Nothing irreversible was done.
- **Model provider and local runtime** for the agent (open questions 9 to 12), and spend limits.
- **Data.** Free sources carry survivorship bias. A survivorship-free equity source is a paid product; say if you want one.
- **Thresholds.** Defaults were kept (significance 0.05 after Bonferroni, soft cap 20 trials per family). Confirm or change in `.env`.
- **Git.** Work is committed locally on branch `build/core`. Nothing was pushed.

## Known gaps and debts

- pyright strict mode only on `domain` (design asks for `engines`, `research`, `data` too).
- No calendar table: the session grid is the union of bar times in a dataset.
- Parquet files are not partitioned by year; DuckDB is not used (ADR 0001).
- No Alembic; migrations are forward-only SQL in `metadb.py`.
- `universe_variants` robustness check from the methodology is not implemented (subperiods, cost stress, parameter neighbourhood, exclude-flagged are).
- Hypothesis `kind` is `strategy` only; `forecast` and `relationship` are not wired.
- Power is estimated analytically from a HAC standard error; the simulation-based estimator exists in `engines/stats/power.py` but the lifecycle does not call it.
- Yahoo adapter: the network path (`fetch_histories`) is covered only by the live suite.
- Lens reviews in reports say "not run" until the agent exists.
- Coverage targets (95% for stats, backtest, research): met for stats and backtest; `research` is close but `report.py` and `robustness.py` are below.

## How to verify

```bash
make check
```

```bash
make test-stats
```

```bash
make test-live
```
