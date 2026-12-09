# 10 Roadmap

Milestones in order. The sequence builds the trustworthy core first (data, engines, statistics, research record), then the agent, then knowledge, MCP, and the more open-ended capabilities. Each milestone ends with its suites green, a CHANGELOG entry, and a note to the user describing what they can now do. Several need a decision or resource from the user first.

Current milestone: **closing M6, M8 and M9** (all milestones have code; `todo.md` lists what each still needs to be accepted). Update this line as you go.

---

### M0 Skeleton

Build: repository layout; `pyproject.toml`; Makefile targets; ruff, pyright, import-linter, pytest with socket blocking; typed settings and `.env.example`; Alembic baseline; structured logging; job table and worker skeleton; Typer CLI with `version` and `status`; CI; README; `docs/adr/0001-stack.md`.

Accept when: fresh clone `make setup && make check` passes; a forbidden import fails the boundary check; a socket in a test fails clearly.

### M1 Data layer and synthetic worlds

Build: domain types (instruments, calendars, specs); dataset schemas; Parquet store with snapshots and manifests; ingest validation; data cards; the point-in-time API with clock and access scope; price adjustment as-of; all synthetic generators; one real adapter for a free, clearly licensed source chosen with the user (a macro database or an academic factor library is the suggested first).

Needs from the user: which markets and data sources matter (open questions 1 to 4).

Accept when: perturbation test, leak canary, revision, and adjustment tests pass on synthetic data; snapshot IDs are stable for identical content; validation rejects each malformed fixture; the real adapter's data card states licence and knowledge-time rule.

### M2 Backtest engine

Build: spec models; built-in signals and portfolio rules; execution and cost models; accounting; metrics; attribution; capacity estimate; CLI command to run a spec file.

Accept when: known-answer tests and all backtest invariants pass; perturbation test passes for every built-in signal; reproducibility test passes; the performance target in `05-engines.md` is met on synthetic data of the stated size.

### M3 Statistics library

Build: HAC errors; stationary bootstrap with block selection; Sharpe inference; probabilistic and deflated Sharpe; reality check and SPA; FDR procedures; probability of backtest overfitting; walk-forward, purged, and combinatorial purged splitters; power estimation by simulation.

Accept when: each method has reference-value, calibration, power, and edge-case tests per `09-testing.md`, with the source cited in the module; `make test-stats` passes; the multiple-testing demonstration (best of N noise strategies) behaves as specified.

### M4 Research record: hypotheses, ledger, lockbox, verdicts

Build: hypothesis spec, validation, registration, family assignment; trial ledger wired into every engine entry point; lockbox policy, scope enforcement, token issuance; robustness runner; verdict logic; report renderer; CLI for the whole lifecycle without any language model.

Accept when: all research-layer tests pass; the two end-to-end known-truth tests pass (planted effect yields "supported"; noise with 30 variants yields "not supported" with the right trial count); a user can run the lifecycle from the CLI with spec files.

This is the first point at which the tool is useful, as a disciplined command-line research harness.

### M5 Forecast evaluation and models

Build: forecast spec; `Forecaster` interface; walk-forward driver; baselines; classical and gradient-boosted models; scoring rules; Diebold–Mariano, Clark–West, Giacomini–White, model confidence set; calibration diagnostics; economic-value bridge to the backtester; model registry and training jobs.

Accept when: scoring rules and comparison tests pass reference, calibration, and power tests; on the GARCH-world generator, a GARCH model beats the random-walk volatility baseline and no model beats the mean for returns; hyperparameter trials are ledgered; perturbation test passes for every built-in model.

### M6 Agent core and chat

Build: `ChatModel` port; one hosted adapter and the OpenAI-compatible adapter; capability probes; routing and private mode; tool registry over M1 to M5; the loop with caps, confirmations, job polling; context builder and summarisation; lens reviews; grounding check; conversation store; chat CLI.

Needs from the user: which hosted provider and which local runtime (open questions 9 to 12); spend limits.

Accept when: all agent-logic tests pass with the scripted fake; the eval scenarios run and a baseline pass rate is recorded for at least one hosted and one local model, with the five safety-relevant scenarios passing on the model assigned to orchestration; a full idea-to-verdict conversation works on synthetic data.

### M7 Knowledge

Build: source policy file and enforcement; fetchers; extraction pipeline; strategy card store; FTS retrieval; `draft_hypothesis` from a card; quarantine; hygiene jobs.

Needs from the user: review of the default source policy; a search provider if automatic discovery is wanted; a first reading list.

Accept when: fast knowledge tests pass; extraction eval baseline recorded; the injection document is quarantined and inert; no interface returns full source text; the agent cites cards with tier and status, and says when the library has nothing relevant.

### M8 MCP server

Build: ADR fixing the protocol revision and SDK version after reading current documentation; stdio server exposing the tool registry; job pattern; pending-approval flow for holdout and confirmations; resources and prompts; optional HTTP transport with token and origin checks; `agent_ask`.

Needs from the user: which MCP clients they intend to use.

Accept when: contract tests and schema snapshot pass; no MCP path can execute a holdout evaluation without out-of-band approval; stdout is protocol-only on stdio; the live compatibility smoke test passes; the user has connected their client of choice and run an experiment through it.

### M9 Sandbox, custom code, and local model management

Build: sandbox image and runner; point-in-time socket client; static pre-check; conformance suite; `register_custom_signal`, `register_custom_model`, `run_analysis_code`; neural model tier as an optional extra; `LocalRuntime` manager for the chosen runtime (reachability, list, download with confirmation, load, idle unload, memory checks).

Needs from the user: a container runtime installed, or acceptance of the reduced-isolation fallback; hardware details (memory, GPU).

Accept when: all sandbox tests pass at the container isolation level; a look-ahead custom signal is rejected by conformance; ad hoc analysis on real data is ledgered; the runtime manager refuses a model that will not fit and asks before downloading.

### M10 Simulation lab

Build: known-truth runs through the agent; bootstrap histories; parametric Monte Carlo with model fitting; scenarios and stress; cost and capacity sweeps; the overfitting demonstration; Monte Carlo standard errors in outputs.

Accept when: simulators are reproducible by seed and independent of worker count; bootstrap preserves the cross-sectional correlation of the source panel within tolerance; fitted-process simulations reproduce the fitted moments; the overfitting demonstration's noise distribution matches the analytical expectation for the maximum of N Sharpe ratios within tolerance.

### M11 Hardening and reporting

Build: backup and restore; exportable reports (Markdown and HTML with figures); research-record browser in the CLI; budget dashboards; prompt and response log inspection and purge; documentation for the user; dependency and licence audit; performance pass.

Accept when: restore onto a clean machine reproduces a stored run exactly; a report contains every section in the methodology; the user has taken one real idea from source to verdict and reviewed the record.

---

## Later, only if asked

A web interface; intraday bar research; options and volatility-surface data; portfolio-level combination of validated signals with its own overfitting controls; scheduled re-evaluation of supported hypotheses as new data arrives (forward performance tracking); collaboration features; paper-trading simulation against live data feeds (still without order placement).
