# Changelog

## Unreleased (2026-12-10, fifth session)

- Hyperparameter tuning inside each training window for forecast models: a `search` on a model in a forecast spec (explicit grid, hard budget, purged k-fold with embargo or nested walk-forward, tuning score). Choices and cross-validation losses at every refit are stored with the run. A tuned model counts as one selection opportunity; the search is in the spec hash, so another grid is another trial (ADR 0003, tuning addendum). HAR and gradient boosting are tunable.
- Fama/French factor data from the Kenneth R. French Data Library (`quantlab data french`) and factor attribution for strategy hypotheses: `attribution: {dataset, factors}` regresses net returns on the factors with HAC errors at evaluation. Supplementary, never part of the verdict, reads factor data only before the factor dataset's own holdout boundary (ADR 0004 addendum).
- `docs/manual.md`: the user manual. CLI: malformed `--params` and `hypothesis power` on a missing dataset give a clear error instead of a traceback; `quantlab models` shows `[baseline]` tags (previously swallowed as markup) and tunable hyperparameters.

- Custom forecasting models in the sandbox (`model/v1`: `fit` / `predict`; state stays in the child), with a conformance suite that runs the walk-forward driver, `quantlab model register / list`, tools `model_register_custom` / `model_list_custom`, and `custom:<hash>` models in forecast specs, hypotheses and power estimates. Example: `examples/models/shrunk_ewma.py`.
- Sandbox: a child process only ever moves forward in decision time (a second pass gets a fresh process), closing a look-ahead route through module-level state that also affected custom signals. Images are labelled with the client's hash and a stale image is refused. Taken from the parked branch and verified: static wall-clock refusal, a conformance universe, an "ignores the data" warning.

- The manual is published to GitHub Pages (`.github/workflows/pages.yml`, `make manual`) and kept honest by `tests/unit/test_manual_sync.py`. Commands, files, signals, models, worlds and the tool count it names must exist, and AGENTS.md makes updating it part of every user-visible change.

## Unreleased (2026-12-09, third session)

- Sandbox verified at the container level; fixed an address-space limit that broke imports under Linux and the CPU-limit signal being ignored for PID 1.
- Forecast hypotheses with the full lifecycle: skill metric, trial count that includes every candidate model tried, robustness checks, one-shot holdout, reports.
- `quantlab signal register / list / status`; CLI runs resolve `custom:<hash>` signals.
- `quantlab simulate scenario / sweep / montecarlo / family-overfit`, with matching tools; simulations are derived from a recorded trial.
- PDF text extraction in the knowledge library (optional `pdf` extra).
- MCP: card resource, forecast-aware comparison prompt. Job queue: claim by kind, list, close interrupted jobs.
- GARCH and HAR can be the benchmark for variance forecasts; Clark-West accepts a differential series.
- `make test-stats` collects every slow test.

## 0.1.0 (2026-12-09)

First build. Core milestones M0 to M5 and M10 engines verified by their suites; M6 to M9 built and tested without a live model or a container runtime (see `todo.md` for what remains to accept each).

- **M0 Skeleton.** uv project, Makefile, ruff, pyright, import-linter contracts, socket-blocked pytest, typed settings, SQLite metadata store with migrations, job queue, CLI, CI workflow.
- **M1 Data.** Dataset schemas with event and knowledge times; content-addressed Parquet snapshots; ingest validation with flags; data cards; point-in-time panel API with access scopes; as-of price adjustment; nine synthetic world generators; Binance and Yahoo adapters.
- **M2 Backtest engine.** Declarative specs; six built-in signals; five portfolio rules; execution lag, participation cap, commission, spread, square-root impact, borrow and financing; exact accounting; metrics; capacity estimate.
- **M3 Statistics.** HAC inference, stationary bootstrap with automatic block length, Sharpe-ratio inference, probabilistic and deflated Sharpe, reality check and SPA, FDR procedures, probability of backtest overfitting, walk-forward and purged splitters, power estimation.
- **M4 Research record.** Hypothesis registry with frozen registration; append-only trial ledger; lockbox with single-use holdout tokens; robustness runner; verdict rules; report renderer; full lifecycle from the CLI.
- **M5 Forecast evaluation.** Proper scoring rules, calibration diagnostics, Diebold-Mariano, Clark-West, Giacomini-White, model confidence set; walk-forward driver; baselines, GARCH(1,1), HAR, gradient boosting; recorded forecast trials; `quantlab forecast`.
- **M6 Agent.** Model port with Anthropic and OpenAI-compatible adapters, capability probes, routing with private mode, turn loop with confirmations and caps, context builder, lens reviews, grounding check, conversation store, `quantlab chat`. Tested with a scripted fake only.
- **M7 Knowledge.** Source policy and allow-list enforcement, fetchers (URL, arXiv API, local folder), strategy cards with versions, quarantine of documents addressing an AI, full-text retrieval, draft hypothesis from a card, ten seed cards.
- **M8 MCP.** Server exposing the tool layer over stdio and guarded HTTP, job pattern, resources, prompts, schema snapshot; holdout requests can only be approved in the CLI.
- **M9 Sandbox (part).** Pipe protocol with a point-in-time client, static pre-check, conformance suite, custom signals by content hash, recorded ad hoc analysis. Verified at the reduced isolation level only.
- **M10 Simulation.** Bootstrap histories, parametric Monte Carlo, scenarios, cost and capacity sweeps, overfitting demonstration; `quantlab simulate`.
- **M11 (part).** Backup and restore with snapshot verification, HTML reports with inline charts, dependency and licence audit.
- **Tool layer.** 26 typed tools shared by the agent and the MCP server.
