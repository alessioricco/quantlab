# quantlab: GitHub descriptions

Text for the repository's page on GitHub. Keep it in step with the README and the manual.

## Short description

For the "About" box (under 350 characters):

> A research instrument for testing trading and forecasting ideas on market data without fooling yourself: pre-registered hypotheses, every trial counted, a one-shot locked holdout, costs included, honest verdicts. CLI, MCP server and an experimental chat agent. Not investment advice.

## Description

quantlab is a research instrument for people who would rather know than hope.

Financial data rewards searching: try enough variants and something will look like a discovery. quantlab makes that self-deception hard. You state a claim before testing it, check whether the test could even detect it, and register it so it can't be quietly edited. Every attempt is recorded and counted, and p-values are adjusted for all of them. The most recent data is locked away and can be used once, for a final check. Costs are mandatory, there is no look-ahead by construction, and the verdict is computed by fixed rules: promising, supported, not supported, inconclusive or not replicated. Never "it works".

What it does:

- Backtests trading strategies with realistic costs, robustness checks and factor attribution
- Evaluates forecasting models walk-forward (GARCH, HAR, gradient boosting and your own), with proper scoring rules and standard comparison tests
- Tests whether a forecast makes money after costs (volatility targeting, direction trading)
- Simulates what results would look like in other worlds, including pure noise
- Runs your own signals and models in a Docker sandbox, checked for look-ahead
- Reproduces every result from its recorded spec, data snapshot, code version and seed
- Exposes all of it through a command line, an MCP server for AI agents, and an experimental chat agent

Daily data from Binance, Yahoo Finance and the Fama-French library. It places no trades and gives no investment advice: a verdict is evidence about the past under stated assumptions.

By Alessio Ricco. Apache-2.0: reuse it freely, with attribution (keep the NOTICE file).

## Topics

`quantitative-finance`, `backtesting`, `forecasting`, `statistics`, `research-reproducibility`, `multiple-testing`, `time-series`, `mcp`, `python`

## Links

- Manual: https://alessioricco.github.io/quantlab/
- Releases: https://github.com/alessioricco/quantlab/releases
- Licence: Apache-2.0 (set automatically by GitHub from `LICENSE`)
