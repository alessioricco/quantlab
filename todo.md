# quantlab: roadmap, status and next steps

Last updated: 2026-12-09, after the third working session.

Related: start with [`docs/getting-started.md`](docs/getting-started.md); decisions in [`docs/adr/`](docs/adr); working notes in [`docs/memory.md`](docs/memory.md); history in [`CHANGELOG.md`](CHANGELOG.md).

## Status at a glance

"Accepted" means the roadmap's acceptance criteria for the milestone are met.

| Milestone | State | What is still open |
|---|---|---|
| M0 Skeleton | Accepted | CI workflow has never run on a remote (nothing was pushed) |
| M1 Data layer | Accepted | No calendar table; no DuckDB |
| M2 Backtest engine | Accepted | |
| M3 Statistics library | Accepted | Measured limitations in `docs/memory.md` |
| M4 Research record | Accepted | |
| M5 Forecast evaluation and models | Accepted for point and probability forecasts | No hyperparameter tuning; no economic-value bridge; no quantile or distribution forecasts |
| M6 Agent core and chat | Built, **not accepted** | No real model call has ever been made; no eval pass rate recorded |
| M7 Knowledge | Built, mostly accepted | No extraction-model baseline; source policy and seed cards await your review |
| M8 MCP server | Built, mostly accepted | You have not connected a client of your own; `agent_ask` not built |
| M9 Sandbox | Accepted for custom signals | Custom forecasting models and the local-runtime manager are not built |
| M10 Simulation lab | Accepted | Simulation through the agent is untested (the agent itself is) |
| M11 Hardening | Partly | Not done: research-record browser, budget dashboard, prompt-log inspection, performance pass |

## What the suites printed (2026-12-09, latest)

- `make check`: ruff clean, pyright 0 errors, 4 import contracts kept, **1200 passed, 30 skipped** in about 90 s. The 30 skips are container tests, which skip when the Docker socket is unreachable (it is inside the build's command sandbox).
- `pytest tests/sandbox` with Docker reachable: **136 passed**, none skipped.
- `make test-stats`: **88 passed** in about 5 minutes.
- `make test-live`: vendor and MCP stdio tests passed earlier; the MCP HTTP test needs to bind a port. Not re-run in this session.
- `make test-eval`: not runnable without a model. Agent behaviour is unverified.

## Done in the third session

- Sandbox verified at the container level; two container-only defects fixed (ADR 0008 addendum).
- Forecast hypotheses with the full lifecycle (ADR 0003 addendum, ADR 0009).
- Custom signals from the command line (`quantlab signal ...`).
- Scenario, cost sweep, Monte Carlo and family-overfitting commands and tools.
- PDF text extraction for the knowledge library.
- MCP card resource; forecast-aware comparison prompt; job queue filters by kind and can close interrupted jobs.
- GARCH and HAR usable as volatility benchmarks; Clark-West accepts a differential series.
- Live arXiv fetch exercised once.
- Design docs, open-questions table and `.env.example` brought in line with what was built.

## Needs you

1. **Configure a model** (see `.env.example`), run `make test-eval`, and record the pass rates here. The five safety scenarios must pass before the agent is trusted.
2. **Review the source policy** in `src/quantlab/knowledge/source_policy.yaml` and the ten seed cards.
3. **Connect an MCP client** of your choice to `quantlab mcp`.
4. **Holdouts.** No real-data holdout was spent. H-2026-0001 and H-2026-0002 are inconclusive, so neither is eligible.
5. **Git.** Everything is committed locally on branch `build/core`. Nothing was pushed.
6. **Data.** Free sources carry survivorship bias. A survivorship-free equity source is a paid product; say if you want one.
7. **Decisions taken on your behalf** are listed in the "Resolved" table of `docs/11-open-questions.md` and in the ADRs. Reverse any of them.

## Next engineering steps, in order

1. `agent_ask` over MCP, after the agent has passed its evals.
2. A factor-returns dataset for attribution, and a macro adapter with vintages.
3. `universe_variants` robustness check; call the simulation-based power estimator from the lifecycle.
4. Hyperparameter tuning inside training windows (purged cross-validation), each tuned configuration a ledger trial.
5. Custom forecasting models in the sandbox.
6. Remaining M11 items.

## Known gaps and debts

Not verified:
- The chat agent with any real model, including job polling against the real job tool.
- A forecast hypothesis through the tool layer, MCP or chat (the CLI path was run end to end); direction targets end to end; forecast hypotheses on real data.
- PDF extraction on a real paper (tested on generated PDFs only).
- The reduced (subprocess) sandbox level on Linux; its address-space limit probably needs headroom there.
- The sandbox image base tag is not pinned by digest; no adversarial review of the container configuration.
- Coverage figures for the full tree (measured only for the core, 94%).

Weak spots:
- Forecast hypotheses: the choice of scoring rule is not counted as a trial; the advance power estimate is rough; `refit_frequency` and `window` checks say nothing for parameter-free models.
- The grounding check accepts a figure if any tool result in the conversation contains it, so a small integer can match by coincidence.
- Hosted Anthropic calls cannot be made deterministic.
- The block bootstrap of a strategy shrinks real effects toward zero; results print the observed values alongside.
- Sandbox conformance fails a signal that uses universe membership, and would pass one that depends only on the calendar date.
- Cards made without an extraction model default to kind `strategy`; a PDF cut short by a limit adds no note to its card.
- Simulation tools do not yet open `custom:<hash>` signals (the backtest, variant and evaluation tools do).

Structure:
- pyright strict mode only on `domain`.
- Agent, knowledge and sandbox tables are created on demand by each package, not through `metadb.MIGRATIONS`.
- Parquet files are not partitioned; no calendar table.
- Knowledge: no periodic replication-link job, no second-model check of cards, no embeddings, no OCR.
- Agent: no streaming replies, no status line, no rubric grader for prose.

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

With Docker running:

```bash
uv run pytest tests/sandbox
```
