# 01 Product

## What it is

A research assistant for one user who wants to build and validate market forecasting tools. The user converses with it; behind the conversation is a set of rigorous engines for data, backtesting, forecast evaluation, statistics, and simulation, plus a library of ideas drawn from serious literature.

A typical session:

> **User:** I read that short-term reversal is stronger after high-volume days. Is that real?
>
> **Agent:** finds the relevant papers in its library and summarises what they claim and on what data; proposes a precise, testable hypothesis with universe, period, metric, and success criterion; checks the data it has; asks the user to confirm; registers the hypothesis; runs the experiment on the exploration period; reports the result with confidence intervals, costs, the number of variants tried so far, and what a sceptic would say; and, if the user wants, spends the one-shot holdout evaluation.

## Roles the agent can take

One agent, several lenses. Each lens is a way of examining the same question, and a good answer usually passes through all of them.

| Lens | Asks |
|---|---|
| **Quant** | Is the hypothesis well-posed? What is the right test? Is the effect statistically distinguishable from noise after accounting for everything we tried? |
| **Trader** | Could this be traded? What are the costs, liquidity, capacity, borrow, and timing? Does the edge survive a realistic execution assumption? |
| **Markets economist** | Why should this effect exist? Who is on the other side? Is it compensation for risk, a behavioural bias, a structural constraint? What would make it disappear? |
| **Sceptic** | How could this result be wrong? Look-ahead, survivorship, data errors, overfitting, regime dependence, publication bias. |

## Capabilities

| Area | The user can |
|---|---|
| **Converse** | Ask questions about markets, methods, and their own results in plain language, in a terminal chat or through any MCP client. |
| **Learn from sources** | Point the agent at a paper or let it search an allow-list of reputable sources. It produces a structured "strategy card" for each idea: the claim, the evidence, the data needed, known criticisms. |
| **Formulate hypotheses** | Turn an idea into a registered, falsifiable specification before any test is run. |
| **Run experiments** | Backtest signals and strategies with costs; evaluate forecasting models walk-forward; compare against baselines. |
| **Build models** | Fit statistical and machine-learning forecasting models locally, from simple baselines to gradient boosting and small neural networks, and register them for evaluation. |
| **Simulate** | Generate synthetic markets with known properties, bootstrap histories, run stress scenarios and Monte Carlo studies of a strategy's or model's behaviour. |
| **Validate** | Get multiple-testing-aware significance, out-of-sample confirmation on protected data, robustness checks, and a plain verdict. |
| **Keep a research record** | Browse every hypothesis, trial, and result; reproduce any of them; export a report. |
| **Choose where thinking happens** | Use a hosted language model, a local one, or a mix by task; run fully offline in a private mode. |
| **Integrate** | Call all of the above as MCP tools from another agent or editor. |

## Non-goals

- **Executing trades.** No broker connection, no order routing, no live position management.
- **Personal investment advice.** The agent reports evidence about hypotheses. It does not tell the user what to buy or how to allocate their money, and it says so if asked.
- **Predictions presented as facts.** Forecasts are probabilistic and are evaluated as such.
- **High-frequency research.** Tick and order-book data, microsecond timing, and co-location effects are out of scope for the first version. Daily and intraday-bar data are in scope.
- **A general web crawler.** Sources come from an allow-list.
- **A multi-user platform.** One user, one machine or small server.
- **A notebook replacement.** The user can still export data and run their own analysis; the tool's value is the disciplined pipeline.

## Verdict vocabulary

The agent uses these words with fixed meanings, defined in `03-methodology.md`:

- **Supported**: passed the pre-registered criterion on exploration data and confirmed on holdout, after multiple-testing adjustment, net of costs.
- **Promising**: passed on exploration data; holdout not yet spent.
- **Not supported**: failed the criterion.
- **Inconclusive**: the test lacked the power to tell, or data quality prevents a conclusion.
- **Not replicated**: a published claim that our test on our data did not reproduce, stated with the differences between their setup and ours.

It never says an idea "works", "is profitable", or "will" do anything.

## Glossary

The full user-facing glossary is [`glossary.md`](glossary.md).

| Term | Meaning |
|---|---|
| Hypothesis | A registered, falsifiable statement with universe, period, metric, test, and success criterion fixed in advance. |
| Family | A group of related hypotheses or variants whose trials are counted together for multiple-testing correction. |
| Trial | One execution of an experiment configuration on real data. Every trial is recorded. |
| Run | The stored record of a trial: specification, data snapshot, code version, seed, results, artefacts. Has a run ID. |
| Exploration period | The portion of history available for developing and testing ideas freely (with trials counted). |
| Holdout (lockbox) | The most recent portion of history, unreadable until a one-shot final evaluation per hypothesis. |
| Point-in-time | Data as it was knowable at a given moment, including publication lags and before later revisions. |
| Signal | A function from point-in-time data to a number per asset per date. |
| Strategy | A rule turning signals into target positions. |
| Forecast model | Something that outputs a point or distributional forecast of a target at a horizon. |
| Baseline | A simple model or strategy that anything more complex must beat. |
| Strategy card | A structured summary of an idea from a source, with provenance and status. |
| Lens | One of the agent's reviewing perspectives: quant, trader, economist, sceptic. |
| Sandbox | The isolated process in which model-written code runs. |
