# 02 Architecture

## Shape

A Python application with three entry points over one core. The core is deliberately usable without any language model: every capability is a typed function with a recorded result. The agent is a client of the core, and so is the MCP server.

```
   terminal chat ─┐                         ┌─ hosted LLM
   MCP clients ───┼─▶ agent (tool loop) ◀──▶┤
   scripts / CLI ─┘        │                └─ local LLM (OpenAI-compatible endpoint)
                           ▼
                 ┌──── tool layer (typed, validated, logged) ────┐
                 ▼                ▼               ▼              ▼
            research          engines          knowledge       models
        (hypotheses,       (backtest,        (sources,       (forecasters,
         ledger, lockbox,   forecast eval,    cards,          training jobs,
         verdicts, reports) stats, simulate)  retrieval)      registry)
                 └───────────────┬────────────────┘
                                 ▼
                    data (point-in-time API over Parquet/DuckDB)
                                 ▲
                         sandbox (untrusted code) reads only through here
```

The MCP server exposes the tool layer directly and, as one additional tool, a full agent turn.

## Stack

Defaults for a single-user research tool. Changing one needs an ADR.

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.13 | The quantitative ecosystem lives here. |
| Packaging | `uv`, `pyproject.toml`, `src/` layout | Reproducible environments are part of reproducible research. |
| Numerics | numpy, scipy, polars (pandas at library boundaries only), statsmodels, scikit-learn, `arch` for volatility models | Standard, well-tested. |
| Optional ML | LightGBM or XGBoost; PyTorch as an optional extra | Not required for the core. |
| Market data store | Parquet files, queried with DuckDB | Columnar, fast, plain files, easy snapshots. |
| Metadata store | SQLite (WAL) via SQLAlchemy Core + Alembic | Hypotheses, trial ledger, runs, jobs, sources, cards, models. |
| Validation | Pydantic v2 | Every tool input and output, every spec. |
| Agent loop | Own implementation, a few hundred lines | The loop is simple; owning it keeps grounding and logging rules enforceable. No agent framework. |
| LLM access | A `ChatModel` port with adapters | Hosted provider(s) and any OpenAI-compatible local endpoint. |
| MCP | The official Python SDK for the Model Context Protocol | See `08-mcp.md`. |
| CLI | Typer; prompt_toolkit and Rich for the chat interface | |
| Background work | A `job` table and a worker process | Long experiments and training runs survive restarts; no broker needed. |
| Sandbox | Subprocess in a container (Docker or Podman) with no network; a reduced-isolation fallback where containers are unavailable | See `06-agent.md`. |
| Retrieval | SQLite FTS5 for keyword search; optional local embeddings stored in the same database | Start lexical; add vectors when it demonstrably helps. |
| Tests | pytest, hypothesis, pytest-socket, respx | See `09-testing.md`. |
| Lint, types, boundaries | ruff, pyright (strict in `domain`, `engines`, `research`), import-linter | |

Check current versions and maintenance status before adding each dependency; do not rely on remembered version numbers or API shapes.

## Directory layout

```
quantlab/
├── AGENTS.md  pyproject.toml  Makefile  alembic/
├── docs/
├── src/quantlab/
│   ├── domain/          # pure types: instruments, calendars, specs, results, verdicts
│   ├── data/            # adapters per source, store, snapshots, point-in-time API, synthetic generators
│   ├── engines/
│   │   ├── backtest/    # signals -> positions -> returns, costs, metrics
│   │   ├── forecast/    # model interface, walk-forward, scoring
│   │   ├── stats/       # inference, bootstrap, multiple testing, CV splitters
│   │   └── simulate/    # Monte Carlo, bootstrap worlds, scenarios
│   ├── models/          # forecaster implementations, training jobs, registry
│   ├── research/        # hypothesis registry, trial ledger, lockbox, verdict logic, reports
│   ├── knowledge/       # source policy, fetch, extract, strategy cards, retrieval
│   ├── agent/           # loop, lenses, prompts, grounding check, conversation store
│   ├── llm/             # ChatModel port, hosted adapters, OpenAI-compatible adapter, local runtime manager
│   ├── sandbox/         # runner, protocol, image definition
│   ├── tools/           # the tool layer: one module per tool group, schemas, registry
│   ├── mcp_server/      # MCP exposure of the tool layer
│   ├── jobs/            # job table, worker
│   ├── entrypoints/     # cli.py, chat.py, worker.py
│   └── config.py
└── tests/
    ├── unit/  engines/  research/  data/  agent/  mcp/
    ├── stats_slow/      # calibration and power tests
    ├── eval/            # agent behaviour evals
    ├── live/            # network contract tests
    └── fixtures/
```

## Dependency rules

Enforced with import-linter:

1. `domain` imports only the standard library, numpy typing, and Pydantic.
2. `data`, `engines`, `models` import `domain` (and `engines` may import `data`'s point-in-time interface). None of them import `llm`, `agent`, `knowledge`, `tools`, or `mcp_server`.
3. `research` imports `domain`, `data`, `engines`, `models`. It is the only package that writes to the trial ledger and the only one that can open the lockbox.
4. `tools` imports everything below it and is the only package `agent` and `mcp_server` call into.
5. `sandbox` runner is called by `tools`; code inside the sandbox image can import only `quantlab.domain`, a thin point-in-time client, numpy-stack libraries, and nothing that touches the network or the metadata store.

## Key decisions

**D1. The core is model-free.** Every research operation is a typed function that can be called from a script or a test. The agent adds conversation, planning, and explanation. This makes the engines testable without an LLM and keeps the science independent of whichever model is fashionable.

**D2. Experiments are declarative specifications.** An experiment is a Pydantic document (data, universe, signal or model reference, parameters, period, costs, evaluation). The engine executes specs. The agent's main job in running research is to write and revise specs, which are easy to validate, diff, store, and reproduce. Free-form code is the exception, confined to defining a new signal or model in the sandbox, which is then referenced by name and content hash from a spec.

**D3. Point-in-time access is the only access.** Research code receives a `Clock`-bound data handle that can return only what was knowable at the simulated time. Details in `04-data.md`.

**D4. The trial ledger and the lockbox are enforced in code, in one package.** Details in `03-methodology.md`. They are not conventions.

**D5. Runs are immutable and content-addressed.** A run record contains the spec, the data snapshot ID, the code version (git commit and a dirty flag), dependency lock hash, seed, results, and artefact hashes. Re-running a spec against the same snapshot and code yields identical numbers; a test asserts this.

**D6. Data snapshots.** Datasets are versioned. A snapshot ID names an exact set of Parquet files by content hash. Updating data creates a new snapshot; old runs still point at what they used.

**D7. One agent, several lenses, not a committee of chatting agents.** The orchestrating loop calls tools. Review lenses (trader, economist, sceptic) are separate model calls with their own instructions that take the draft findings and return structured critiques, which the orchestrator must address in the reply. This gives independent scrutiny without unbounded agent-to-agent conversation. The sceptic review may be routed to a different model from the one that did the work.

**D8. Model routing by task.** A routing table maps task types (planning, review, extraction, summarisation, classification, code writing) to configured models, hosted or local. A private mode forces everything local.

**D9. Long work is a job.** Tools that may run longer than a few seconds enqueue a job and return its ID; the caller polls. This suits both chat (the agent reports progress) and MCP (stateless requests).

**D10. Untrusted in, structured out.** Web content and model-written code are untrusted. Models that read web content have no tools and return fixed schemas. Model-written code runs in the sandbox. Tool inputs from any model are validated against schemas and resource budgets.

**D11. Budgets everywhere.** Per-conversation and per-day caps on hosted-model spend, sandbox CPU time, job concurrency, web fetches, and, most importantly, on trials per hypothesis family (a soft cap that makes the agent stop and discuss instead of grinding through variants).

**D12. Determinism.** Seeds are explicit inputs. Parallel work uses independent seeded streams derived from the run seed. Results do not depend on worker count or scheduling.

## Configuration and secrets

Typed settings from environment variables and an optional git-ignored `.env`; `.env.example` documents each. Provider keys and vendor keys come from the environment only. The sandbox never receives secrets. A `QUANTLAB_PRIVATE=true` setting disables every hosted-model adapter and every outbound request except to configured local endpoints and data vendors (and, optionally, those too).

## Storage layout

```
~/.quantlab/                (or a configured directory)
├── meta.sqlite             hypotheses, ledger, runs, jobs, sources, cards, models, conversations
├── data/<dataset>/<snapshot>/*.parquet
├── artefacts/<run_id>/     results.json, series.parquet, figures, report.md
├── models/<model_id>/      fitted parameters, metadata
├── sources/<sha256>        fetched documents (private, not redistributed)
└── logs/
```

Backup is copying this directory with the SQLite online-backup API for the database. Provide a `quantlab backup` command.

## Observability

Structured logs with conversation, turn, tool-call, job, and run IDs. Every model call is logged with model name, token counts, cost, latency, and a hash of the prompt (full prompts and responses are stored in a separate table the user can inspect or purge). A `quantlab status` command shows job queue, today's spend, trial counts by family, and lockbox state.
