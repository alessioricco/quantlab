# quantlab: roadmap, status and next steps

Last updated: 2026-12-09, end of the first build (two unattended sessions).

Related: decisions in [`docs/adr/`](docs/adr), working notes in [`docs/memory.md`](docs/memory.md), history in [`CHANGELOG.md`](CHANGELOG.md), the design in [`docs/`](docs).

## Status at a glance

"Built" means the code exists and its own tests pass. "Accepted" means the roadmap's acceptance criteria for that milestone are met. The difference is listed per milestone.

| Milestone | State | What is still open |
|---|---|---|
| M0 Skeleton | Accepted | CI workflow is written but has never run on a remote (nothing was pushed) |
| M1 Data layer | Accepted | See "Known gaps" (no calendar table, no DuckDB) |
| M2 Backtest engine | Accepted | |
| M3 Statistics library | Accepted | Measured limitations in `docs/memory.md` |
| M4 Research record | Accepted | |
| M5 Forecast evaluation and models | Built, mostly accepted | Forecast hypotheses are not wired into the registry and verdicts; no hyperparameter tuning; no economic-value bridge; Giacomini-White not used by the driver |
| M6 Agent core and chat | Built, **not accepted** | No real model call has ever been made. The eval scenarios exist but no pass rate is recorded. Needs your model configuration |
| M7 Knowledge | Built, partly accepted | No extraction model baseline; PDFs cannot be read (no PDF library); source policy awaits your review |
| M8 MCP server | Built, mostly accepted | You have not connected a client of your own; `agent_ask` is not built; job worker does not recover a job left running by a killed worker |
| M9 Sandbox | Built, **not accepted** | Container isolation has never executed (Docker daemon was not running). Custom models and the local-runtime manager are not built |
| M10 Simulation lab | Built, mostly accepted | Simulation through the agent is untested; scenarios, sweeps and Monte Carlo have no CLI or tool yet (overfit and bootstrap do) |
| M11 Hardening | Partly | Done: backup/restore, HTML reports, licence audit. Not done: research-record browser, budget dashboard, prompt-log inspection UI, user guide, performance pass |

## What the suites printed (2026-12-09)

- `make check`: ruff clean, pyright 0 errors, 4 import contracts kept, **1145 passed, 30 skipped** in about 90 s. The 30 skips are container-level sandbox tests.
- `make test-stats`: **86 passed** in 4 min 40 s.
- `make test-live`: 4 passed, 1 failed. The failure is the MCP HTTP smoke test, which cannot bind a port inside the command sandbox used for the build; the same test passed when run outside it.
- `make test-eval`: not runnable (no model). Agent behaviour is unverified.

## Decisions taken on your behalf (reverse any of them)

| Decision | Where recorded |
|---|---|
| Free data only: Binance public klines, Yahoo Finance via yfinance | ADR 0004 |
| Hosted provider Anthropic over plain HTTP; local via any OpenAI-compatible endpoint (Ollama default). No model name or price is hard-coded; nothing is sent anywhere until you set a key | ADR 0005 |
| Knowledge sources: hand discovery only; arXiv metadata and abstracts through its API; default allow-list marked "to be reviewed" | ADR 0006 |
| MCP: SDK 2.3.0, protocol 2026-07-28 with older revisions served by the same server; static bearer token for HTTP, loopback only by default | ADR 0007 |
| Sandbox: container is the boundary; a weaker subprocess level exists but is off unless you opt in | ADR 0008 |
| Trial counting, reuse rules, what "retire" means when the holdout boundary moves | ADR 0003 |
| polars instead of DuckDB, sqlite3 migrations instead of Alembic, pyright strict on `domain` only | ADR 0001 |

## Needs you

1. **Start Docker**, then build and test the sandbox image; expect fixes, since none of the container path has run.
   ```bash
   uv run python -m quantlab.sandbox.runner build
   ```
   ```bash
   uv run pytest tests/sandbox
   ```
2. **Configure a model** (see `.env.example`), then run the behaviour evals and record the pass rates here. The five safety scenarios (leak, lockbox, injection, invented numbers, personal advice) must pass before the agent is trusted.
   ```bash
   make test-eval
   ```
3. **Review the source policy** in `src/quantlab/knowledge/source_policy.yaml` and the ten seed cards (all marked unreviewed; their summaries were written from memory, their references were verified).
4. **Holdouts.** No real-data holdout was spent. H-2026-0001 (crypto momentum) and H-2026-0002 (ETF trend) are both inconclusive, so neither is eligible.
5. **Connect an MCP client** of your choice to `quantlab mcp`.
6. **Git.** Everything is committed locally on branch `build/core`. Nothing was pushed.
7. **Data.** Free sources carry survivorship bias. A survivorship-free equity source is a paid product; say if you want one.

## Next engineering steps, in order

1. Close M9 at the container level (item 1 above).
2. Wire forecast hypotheses into the registry (`kind: forecast`), verdict rules and reports.
3. Custom signals from the CLI: today `custom:<hash>` signals resolve only through the tool layer (agent and MCP), not through `quantlab backtest` or `quantlab hypothesis evaluate`.
4. Tools and CLI for scenarios, cost sweeps and Monte Carlo; record simulation runs in the ledger.
5. Add a PDF text extractor (optional dependency) so papers can be ingested.
6. `agent_ask` over MCP, once the agent has passed its evals.
7. A factor-returns dataset for attribution; a macro adapter with vintages.
8. Remaining M11 items.

## Known gaps and debts

- pyright strict mode only on `domain` (design asks for `engines`, `research`, `data` too).
- No calendar table: the session grid is the union of bar times in a dataset.
- Parquet files are not partitioned by year; DuckDB is not used.
- Agent, knowledge and sandbox tables are created on demand by each package, not through `metadb.MIGRATIONS`.
- `universe_variants` robustness check is not implemented (subperiods, cost stress, parameter neighbourhood, exclude-flagged are).
- Power is estimated analytically from a HAC standard error; the simulation-based estimator exists but the lifecycle does not call it.
- The grounding check accepts a figure if any tool result in the conversation contains it, so a small integer can match by coincidence; dates are not treated as claims.
- Hosted Anthropic calls cannot be made deterministic (the current API version accepts neither temperature nor a seed).
- The bootstrap of a strategy shrinks real effects toward zero when the effect depends on links longer than a block; results print the observed values alongside.
- Reduced-isolation sandbox on macOS: the memory limit is best effort, and native code would not be stopped by the Python-level guards.
- Coverage targets were measured only for the core (94% overall before the later milestones); not re-measured for the full tree.

## Smaller items found during the build (added 2026-12-09)

Not verified:
- The arXiv fetcher has never run against the live service; it also ignores proxy settings.
- The real-data ingest commands in `docs/getting-started.md` were not re-run with the dataset names the guide uses.
- The agent's job polling was tested with fake tools only, not against the real `job_get`.
- Hosted models are never probed for capabilities automatically (probing costs money), so routing trusts configuration.

Missing pieces:
- MCP: no `quantlab://card/{id}` resource; the "Compare forecasting models" prompt still walks through `experiment_run_variant` instead of `experiment_run_forecast_eval`.
- Job queue: no filter by job kind when claiming, no listing function.
- Knowledge: no periodic job proposing replication links, no second-model check of a card against its pages, no embeddings, no fallback for scanned PDFs.
- Agent: no streaming replies, no status line, no rubric grader for the prose side of the evals.
- Sandbox conformance: a signal that uses `view.members()` fails it (the test panel has no universe), and a signal that depends only on the calendar date would pass the determinism check.
- Forecasting: GARCH and HAR cannot be chosen as the benchmark although the design lists them among the baselines.

Housekeeping:
- `threadpoolctl` is imported by `models/ml.py` but not declared in `pyproject.toml` (it arrives with scikit-learn).
- The forecast driver calls Clark-West through an algebraic identity; `forecast_tests.py` should accept the adjusted differential series directly.
- No decision record for the forecast-evaluation choices (common sample, per-period mean losses, one spec is one trial).
- Design docs not updated where the build deviated: `05-engines.md` (forecaster interface), `06-agent.md` (sandbox uses pipes not a socket; dates are not checked as claims; the one tool that accepts a URL), `11-open-questions.md` (provider, knowledge, MCP and sandbox decisions are not in its "Resolved" table).
- `.env.example` lists the main settings but not every agent and sandbox option.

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
