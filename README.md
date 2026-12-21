# quantlab

By **Alessio Ricco**.

A research instrument for testing ideas about markets without fooling yourself. You write a hypothesis down before testing it; every experiment is counted; the most recent data is locked away for a single final check; and the verdict is computed by fixed rules, not chosen.

It does not place trades and does not give investment advice. "Supported" means evidence about the past under stated assumptions.

**Version 0.2.0**, the first public release ([changelog](CHANGELOG.md), [how releases are made](docs/releasing.md)). The chat agent ships as **experimental**: it has never been evaluated against a real language model.

**Status:** the model-free core (data, backtesting, forecasting, statistics, simulation, hypothesis lifecycle, reports) is tested and usable from the command line. The knowledge library, MCP server and code sandbox are tested; the chat agent has never run against a real language model; [`todo.md`](todo.md) says exactly what each still needs before it should be trusted.

**Read the manual: [`docs/manual.md`](docs/manual.md)**, the story of what quantlab does and why, with real output from every step. It is also published as a web page at <https://alessioricco.github.io/quantlab/>, rebuilt from that file on every push to `main`.

To have questions answered every morning (with answers on Telegram if you like), see [`docs/routines.md`](docs/routines.md).

Unfamiliar term (holdout, trial, verdict, track record)? See [`docs/glossary.md`](docs/glossary.md).

**Then follow [`docs/getting-started.md`](docs/getting-started.md)**: install, a ten-minute tour on a market where the truth is known, real data, forecasting, simulation, the knowledge library, MCP, and what is not yet verified.

## Quick start

```bash
make setup
```

```bash
make check
```

A complete example on a synthetic market where the truth is known (a planted signal):

```bash
uv run quantlab data synth planted --seed 11 --params '{"ic": 0.05}'
```

```bash
uv run quantlab hypothesis draft examples/planted_hypothesis.yaml
```

The draft command prints an ID such as `H-2026-0001`. Use it below.

```bash
uv run quantlab hypothesis power H-2026-0001
```

```bash
uv run quantlab hypothesis register H-2026-0001
```

```bash
uv run quantlab hypothesis evaluate H-2026-0001
```

```bash
uv run quantlab hypothesis holdout H-2026-0001
```

```bash
uv run quantlab hypothesis report H-2026-0001 --out report.md
```

`register` and `holdout` ask for confirmation: registration freezes the metric, test and success criterion; the holdout can be spent once per hypothesis and its result is recorded whatever it is.

## Real data

Market bars come from FinancialData, the owner's market-data warehouse (read-only, `FD_DATA_ROOT` in `.env`); quantlab never downloads them itself:

```bash
uv run quantlab data fdata binance:BTCUSDT:1d binance:ETHUSDT:1d
```

The free sources behind it are biased: the instrument list is chosen today, so anything that died is missing, and publication times are assumed. The data card (`quantlab data card <dataset>`) says so, and every report repeats it. Two worked examples on these sources are in [`examples/`](examples) with their reports in [`reports/`](reports); both came out *inconclusive*, and the power estimate said they would before a single trial was spent.

## What the commands do

| Command | Purpose |
|---|---|
| `quantlab status` | Jobs, trial counts by family, holdout boundaries |
| `quantlab data synth / fdata / french / shiller / excess / list / card` | Create, ingest and describe datasets |
| `quantlab hypothesis validate / draft / register` | Write an idea down and freeze it |
| `quantlab hypothesis power` | Smallest effect the registered test could detect, before spending a trial |
| `quantlab hypothesis variant <id> spec.yaml` | Try a variant; each distinct one is counted, and the 21st stops to ask |
| `quantlab hypothesis evaluate` | Registered test on exploration data, adjusted for every trial in the family |
| `quantlab hypothesis holdout` | The one-shot check on locked-away data |
| `quantlab hypothesis report / list / abandon` | The research record |
| `quantlab backtest spec.yaml --family f` | An ad hoc run, still recorded |
| `quantlab trials` | The ledger, including failed and unfinished runs |
| `quantlab forecast spec.yaml --family f` / `quantlab models` | Walk-forward comparison of forecasting models against a baseline |
| `quantlab simulate overfit / bootstrap / scenario / sweep / montecarlo / family-overfit` | How good would the best of N look if nothing were real; a strategy across alternative histories, shocks, costs and simulated futures |
| `quantlab signal register / list / status` | Custom signals that run only in the sandbox |
| `quantlab knowledge list / search / show / ingest-file / ingest-url` | Strategy cards from an allow-list of sources |
| `quantlab mcp` | Serve the same tools to MCP clients (stdio; `--http` on loopback with a token) |
| `quantlab holdout pending / approve` | Holdout requests filed by an agent or MCP client; only you approve |
| `quantlab chat` | Conversational agent (needs a model configured in `.env`) |
| `quantlab backup DEST` / `quantlab restore SRC` | Copy and verify the whole research record |

## How it keeps you honest

- **No look-ahead.** Signals see data only through a view bound to one decision time. Tests alter all later data and require bit-identical earlier output.
- **Every trial counted.** Engines refuse real data without a ledger entry; the ledger is append-only at the database level.
- **Protected holdout.** The most recent 20% of history (at most five years) cannot be read by exploration code. One token per hypothesis, issued only for a promising result and with your confirmation.
- **Costs are mandatory.** A zero-cost or same-close-execution spec cannot be registered.
- **Fixed verdicts.** Promising, supported, not supported, inconclusive, not replicated, each with a rule.

## Layout

`src/quantlab/domain` (specs), `data` (store, point-in-time API, synthetic worlds, adapters), `engines` (backtest, stats, forecast, simulate), `models` (forecasters), `research` (ledger, lockbox, registry, verdicts, reports), `tools` (typed tool layer), `knowledge`, `agent` and `llm`, `mcp_server`, `sandbox`, `entrypoints` (CLI). Design documents are in [`docs/`](docs); decisions made while building are in [`docs/adr/`](docs/adr); working notes for whoever continues are in [`docs/memory.md`](docs/memory.md).

## Tests

| Suite | Command | Needs |
|---|---|---|
| Fast | `make check` | nothing (no network, no language model) |
| Statistical calibration | `make test-stats` | a few minutes |
| Vendor contracts | `make test-live` | network |

## Author and licence

quantlab is written by **Alessio Ricco** (<https://github.com/alessioricco>) and released under the [Apache License 2.0](LICENSE) (SPDX: `Apache-2.0`). You may use, modify and redistribute it, including commercially. Anything you redistribute, original or modified, must keep the [`NOTICE`](NOTICE) file and the copyright notices that name the author, and must say which files you changed. If you build on quantlab in published work, please credit it as "quantlab by Alessio Ricco".
