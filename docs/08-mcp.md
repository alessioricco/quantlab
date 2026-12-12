# 08 MCP interface

The Model Context Protocol server lets other agents, editors, and chat clients use quantlab's capabilities. It is a thin exposure of the tool layer in `06-agent.md`, with the same validation, logging, ledger, and lockbox rules.

## Protocol status (checked December 2026; re-check before implementing)

- The specification is published at modelcontextprotocol.io. The revision current at the time of writing is dated 2026-07-28. It reworked the protocol to be stateless: protocol-level sessions were removed, each request carries its protocol version and client information, and the streamable HTTP transport was simplified.
- The official Python SDK is the `mcp` package. Its 2.x line is the current stable release and 1.x is in maintenance. Use the current stable line and its documentation; examples written for 1.x may not apply.
- Read the current specification's sections on transports, tools, resources, prompts, long-running operations, authorization, and deprecated features before designing against any feature. Some features present in earlier revisions have been deprecated.

Record the targeted protocol revision and SDK version in `docs/adr/` when M8 starts.

## Design consequences of a stateless protocol

- **No server-side conversational state keyed to a connection.** Anything that spans calls is identified explicitly in arguments and results: `conversation_id`, `hypothesis_id`, `run_id`, `job_id`.
- **Long work uses the job pattern.** A tool that starts an experiment returns a job ID immediately; `job_get` returns status, progress, and, when finished, the run ID (the tools are `job_get`, `job_list`, `job_cancel`). If the current specification offers a standard mechanism for long-running tool calls that the SDK supports, adopt it in addition, keeping `get_job` for clients that do not.
- **List endpoints are static** for a given server version and configuration: the tool list does not vary per client.

## Transports

- **stdio** by default: the client launches `quantlab mcp` as a subprocess. Log to stderr only; stdout carries protocol messages exclusively.
- **Streamable HTTP** optional, for clients on the same machine or a trusted network: bind to localhost by default; require a bearer token from configuration; validate the `Origin` header; refuse to start bound to a non-loopback address without an explicit setting and a configured token. Follow the specification's current authorization guidance if exposing beyond localhost. On a Linux server, `scripts/mcp_service.sh` runs it as a systemd user service on 127.0.0.1 with a generated token; remote clients reach it through an SSH tunnel (docs/routines.md, "Running on a server").

## Tools exposed

The tool registry marks which tools are exposed over MCP. Names are prefixed by group for clarity.

| Tool | Side-effect class | Notes |
|---|---|---|
| `knowledge_search`, `knowledge_get_card` | read | Cards and references only; never full source text. |
| `knowledge_ingest` | network | Allow-list enforced server-side. |
| `data_list`, `data_card`, `data_describe` | read | Exploration scope only. |
| `hypothesis_draft`, `hypothesis_validate` | read | |
| `hypothesis_register` | write-record | Requires `confirm: true`. |
| `hypothesis_list`, `hypothesis_get`, `family_summary` | read | |
| `experiment_validate`, `experiment_estimate_power` | read | |
| `experiment_run_backtest`, `experiment_run_forecast_eval`, `experiment_run_robustness` | spend-trial | Return a job ID. Ledgered with initiator `mcp:<client name>`. |
| `hypothesis_evaluate` | spend-trial | Computes the registered primary test on exploration data. |
| `holdout_request` | spend-holdout | See below. |
| `forecast_track_record` | read | How a hypothesis's matured live forecasts did (ranges and volatility); independent subset with intervals. |
| `forecast_live` | write-record | Live forecast from an evaluated forecast hypothesis (ADR 0010): reads the holdout range, records the exposure, scores nothing. |
| `run_get`, `run_series`, `run_compare`, `report_render` | read | |
| `model_list`, `model_train`, `model_register_custom` | job / sandbox | |
| `signal_list`, `signal_register_custom` | sandbox | |
| `simulate_known_truth`, `simulate_bootstrap`, `simulate_monte_carlo`, `simulate_scenario` | job | |
| `sandbox_run_analysis` | spend-trial on real data | |
| `job_get`, `job_cancel`, `job_list` | read / control | |
| `system_status`, `system_budget` | read | |
| `agent_ask` | varies | Runs one full agent turn: `{ conversation_id?, message }` returns the reply, citations, run IDs, and any pending confirmations. Lets a simple client get the conversational experience. |

Tool descriptions matter: a calling model chooses tools from them. Each description says what the tool does, when to use it, what it costs (a trial, holdout, time), and what to call next. Input schemas use enums and bounded numbers; outputs are structured and include a short human-readable summary.

### Confirmations over MCP

Calling clients are often other AI agents. Actions that spend something irreplaceable must not be triggered by an agent's own momentum.

- `hypothesis_register` and trial-spending tools beyond the family soft cap require an explicit `confirm: true` argument, and their descriptions tell the calling model to obtain the user's agreement first.
- **`holdout_request` never executes directly from an MCP call.** It creates a pending request and returns its ID. The user approves it out of band: in the quantlab CLI (`quantlab holdout approve <id>`) or, if the client supports the protocol's user-elicitation feature and the server is configured to trust it, through that. This keeps the lockbox under human control regardless of which client is connected.
- `agent_ask` cannot approve confirmations on its own behalf; it returns them as pending.

## Resources and prompts

- **Resources** (read-only, addressable): `quantlab://hypothesis/{id}`, `quantlab://run/{id}`, `quantlab://run/{id}/report`, `quantlab://card/{id}`, `quantlab://dataset/{id}/card`. Useful for clients that let users attach context.
- **Prompts** (templates the user can invoke from a client): "Test an idea" (walks through draft, register, power check, run), "Replicate a paper" (from a card), "Review a result as a sceptic", "Compare forecasting models".

Check the current specification for the status of each feature before implementing; implement tools first, then resources and prompts.

## Safety

- Every MCP call passes through the same tool layer: schema validation, budgets, ledger, lockbox, sandbox. The server adds no privileged paths.
- Tool results returned to clients are data. They may contain text originating from sources or model-written output; mark such fields clearly in the schema (`untrusted_text`) so clients can treat them accordingly.
- No tool accepts file paths, shell commands, SQL, or URLs outside the allow-list.
- Per-client rate limits and the global budgets apply. The client's declared name is recorded with every ledger entry.
- No secrets, raw source documents, or holdout-period data are reachable through any tool or resource.

## Testing

- **In-process contract tests** using the SDK's client against the server: list tools and validate every schema; call each read tool on a seeded database; start a job and poll it to completion; confirm that `holdout_request` returns pending and that no path executes a holdout evaluation without approval; confirm stdout carries only protocol messages on stdio.
- **Schema snapshot test:** the published tool list and schemas are compared with a checked-in snapshot so interface changes are deliberate.
- **Compatibility smoke test** (`make test-live`): launch the server and connect with the SDK's own client over stdio and HTTP. If the user names specific client applications they intend to use, add a manual checklist for those.
