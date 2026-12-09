# quantlab design documents

Design set for a coding agent to build a conversational quantitative research agent: it reads serious sources, turns ideas into registered hypotheses, builds forecasting models, runs backtests and simulations with strict statistical controls, and reports what the evidence supports. Usable through a terminal chat and as an MCP server. Hosted and local language models are both supported.

"quantlab" is a placeholder name. The tool is a research instrument: it does not place trades and does not give personal investment advice.

## How to use this

1. Create an empty repository and copy these files into its root, keeping the layout.
2. Read `docs/03-methodology.md`; it defines what the tool will and will not let you do, and why.
3. Read `docs/11-open-questions.md` and answer what you can. Markets, data sources, and model providers matter most.
4. Start your coding agent in the repository and tell it: "Read AGENTS.md and begin milestone M0."
5. Review at the end of each milestone. The roadmap lists what the agent needs from you before each one.

The agent replaces this README with a real one during M0.

## Files

| File | Contents |
|---|---|
| `AGENTS.md` | Entry point: priorities, working method, commands, rules, definition of done. |
| `CLAUDE.md` | One-line import of `AGENTS.md` for Claude Code. |
| `docs/01-product.md` | Scope, the agent's lenses, capabilities, non-goals, verdict vocabulary, glossary. |
| `docs/02-architecture.md` | Stack, layers, directory layout, dependency rules, key decisions. |
| `docs/03-methodology.md` | Hypothesis lifecycle, trial ledger, lockbox, bias controls, statistical toolkit, verdict rules. |
| `docs/04-data.md` | Point-in-time data model and API, snapshots, validation, sources guidance, synthetic generators. |
| `docs/05-engines.md` | Backtest engine, forecast evaluation, model tiers, simulation. |
| `docs/06-agent.md` | Conversation loop, lens reviews, grounding check, tool layer, model providers and local models, sandbox. |
| `docs/07-knowledge.md` | Source policy and tiers, fetching, strategy cards, retrieval. |
| `docs/08-mcp.md` | MCP server design, tools, confirmations, safety, tests. |
| `docs/09-testing.md` | Engine tests, statistical calibration tests, agent evals, sandbox and MCP tests. |
| `docs/10-roadmap.md` | Twelve milestones with acceptance criteria and what each needs from you. |
| `docs/11-open-questions.md` | Assumptions made, questions for you, risks. |
| `docs/adr/0000-template.md` | Template for architecture decision records. |

## Checked facts

Model Context Protocol and local-runtime details were checked on 5 December 2026 and will drift; the agent is told to re-read current documentation before each integration.
