# 11 Open questions and assumptions

The brief described a conversational agent that acts as quant, trader, and financial expert; builds models and tests hypotheses on markets; can use and launch local models; learns candidate strategies from high-quality web sources; exposes an MCP interface; and will be used to build models and simulations for validating market forecasting tools. Everything more specific is an assumption, listed here so it can be corrected cheaply.

When the user answers a question, move it to "Resolved" with the date and update the affected doc.

## Assumptions made

| # | Assumption | Where it matters | If wrong |
|---|---|---|---|
| A1 | **Research only. No order execution, no broker connection.** | Scope, safety. | Adding execution is a different product with different risks; it would need its own design and should not be bolted on. |
| A2 | The agent does not give personal investment advice; it evaluates hypotheses and methods. | Agent conduct. | This one is a design position, not a guess; changing it is not recommended. |
| A3 | Single user, running on their own machine or a small server. | Storage, auth, budgets. | Multi-user needs accounts and per-user ledgers. |
| A4 | Python, Parquet and DuckDB for data, SQLite for metadata. | Stack. | ADR to change. |
| A5 | Daily data first; intraday bars later; no tick or order-book research. | Data schema, engine timing. | Intraday needs session-aware timing and much more storage; tick data is out of scope. |
| A6 | "Local models" means both local language models (through a local runtime) and locally trained forecasting models. | `06-agent.md`, `05-engines.md`. | If only one was meant, drop the other's milestone work. |
| A7 | Interface is a terminal chat plus MCP; no web UI in the first version. | Entry points. | A web UI can sit on the same tool layer later. |
| A8 | Hosted language models are allowed for some tasks, with a private mode that forces everything local. | Routing. | If nothing may leave the machine, set private mode as the default and plan for a capable local model. |
| A9 | The default source policy (peer-reviewed research, working papers and institutional research, established practitioner research and textbooks; retail content excluded) matches what the user meant by "best sources". | `07-knowledge.md`. | Edit the policy file. |
| A10 | A strict methodology (pre-registration, counted trials, protected holdout) is wanted even though it adds friction. | Everything. | The friction is the product. Soft caps and policy parameters are configurable; the ledger and lockbox are not optional. |

## Questions for the user

### Markets and data (before M1)

1. Which asset classes and markets first: equities (which countries), futures, foreign exchange, crypto, rates, volatility?
2. What forecasting targets matter most: returns, direction, volatility, correlations, macro releases, something else? At what horizons?
3. What data do you already have or pay for? Any vendor subscriptions or broker data feeds?
4. Budget for data. Survivorship-free equity history with point-in-time fundamentals is usually a paid product; starting with free sources means accepting stated biases.
5. How much history, and how should the holdout boundary be set (default: most recent 20 percent, at most five years)?

### Research practice (before M4)

6. Are the default thresholds acceptable: significance 0.05 after adjustment, family soft cap of 20 trials, a stricter hurdle for new return predictors?
7. Do you already have ideas, models, or backtests you want brought in? Past work that used the full history has already "seen" the holdout; decide how to treat it.
8. What does a useful result look like to you: a statistical finding, an economic-value estimate net of costs, or both?

### Language models and hardware (before M6 and M9)

9. Which hosted model provider, if any? Monthly spend limit?
10. Which local runtime do you use or prefer? Which local models do you have in mind?
11. Hardware: memory, GPU and its memory, disk space. This decides which local models are realistic for orchestration versus only for extraction and summarisation.
12. Is any material too sensitive to send to a hosted model (your own strategies, proprietary data)? Should private mode be the default?
13. Is a container runtime (Docker or Podman) available for the sandbox?

### Knowledge (before M7)

14. Review the tiers in `07-knowledge.md`. Any venues to add or exclude?
15. Do you have institutional or personal access to journals? The tool will not bypass paywalls; you can supply PDFs.
16. Which web search provider for source discovery, or discovery by hand only?
17. A first reading list: ten to twenty papers or topics to seed the library.

### MCP and integration (before M8)

18. Which MCP clients will connect (desktop chat applications, editors, your own agents)?
19. Local stdio only, or also HTTP on your network?
20. Should other agents be allowed to spend trials on their own, or should every trial-spending call need your confirmation?

## Risks to keep in view

- **Agent-accelerated overfitting.** An agent that can try a hundred variants in an afternoon will find noise that looks like signal. Mitigated by the ledger, family caps, adjusted statistics, and the lockbox; watch that convenience features do not erode them.
- **Data quality dominates.** Free data with survivorship bias or assumed publication lags can produce confident wrong answers. Data cards and report caveats must stay prominent.
- **Holdout depletion.** Every final evaluation uses up some of the holdout's value. Encourage power checks and synthetic validation first; consider forward tracking (new data as it arrives) as the long-run answer.
- **Local model capability.** Small local models may be unreliable at tool calling and at careful reasoning. Capability probes and honest status reporting matter more than optimistic defaults.
- **Fast-moving interfaces.** The MCP specification and SDK, provider APIs, and local runtimes change often. Each integration starts with reading current documentation.
- **Model-written code.** Useful and risky. The container is the boundary; do not let the reduced-isolation fallback become the norm.
- **Source terms and copyright.** Fetch only where permitted; store sources privately; cards summarise in original wording with references.
- **Mistaking the tool for an oracle.** A "supported" verdict is evidence about the past under stated assumptions. The agent's wording, the fixed verdict vocabulary, and the reports should keep that clear.

## Resolved

| Date | Question | Answer |
|---|---|---|
| 2026-12-09 | 1, 3, 4: markets, existing data, budget | User instruction for the first build: free sources only, Yahoo Finance libraries and Binance's free API. Built: Binance spot daily bars (20 large USDT pairs) and Yahoo daily bars (20 ETFs). No paid vendor chosen. See ADR 0004. |
| 2026-12-09 | 5: holdout boundary | Default policy kept (most recent 20% or five years, whichever is shorter). Binance holdout from 2025-01-28; Yahoo from 2022-07-21. |
| 2026-12-09 | 9, 10: model provider and local runtime | Decided without the user, reversible: Anthropic over plain HTTP for hosted, any OpenAI-compatible endpoint for local (Ollama by default). No model name or price is defaulted and no call has been made. Default spend caps: 2 USD per conversation, 10 USD per day. See ADR 0005. |
| 2026-12-09 | 13: container runtime | Docker Desktop is available; the sandbox passes all its tests at the container level. The weaker subprocess level stays off unless enabled. See ADR 0008. |
| 2026-12-09 | 14 to 17: knowledge | Decided without the user, to be reviewed: default tier lists in `source_policy.yaml`; discovery by hand only (no search provider); ten seed cards. See ADR 0006. |
| 2026-12-09 | 19, 20: MCP | stdio by default, HTTP on loopback with a token. Other agents may spend trials up to the family soft cap, need `confirm` beyond it and for registration, and can never spend a holdout. See ADR 0007. |
| 2026-12-09 | 6: thresholds | Defaults kept and configurable through settings: significance 0.05 after Bonferroni, soft cap 20. The stricter hurdle for new return predictors is available as a constant but not applied automatically. Not confirmed by the user. |
