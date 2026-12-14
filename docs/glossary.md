# Glossary

The words quantlab uses, in plain language. Terms are grouped by topic; within a group they are in the order you are likely to meet them. The rules behind them are in [`03-methodology.md`](03-methodology.md); the commands are in the [manual](manual.md).

## The research record

- **Research record.** Everything quantlab has recorded: data snapshots, hypotheses, trials, runs, verdicts, live forecasts. It lives in `$QUANTLAB_HOME` (on the operative copy, `~/Zettabyte/quantlab/.quantlab` on turing). It is not committed to git; `quantlab backup` copies it.
- **Hypothesis.** A claim written down before it is tested: universe, period, metric, statistical test, significance, the minimum effect worth having, kill criteria, and the baseline it must beat. It has an ID such as `H-2026-0007`.
- **Draft.** A hypothesis that is recorded but can still be changed (`hypothesis revise`). Drafting runs nothing and spends nothing.
- **Registration.** Freezing a draft (`hypothesis register`). After it, the claim, metric, test and success criterion can never be edited; a change of mind is a new, linked hypothesis. It needs your explicit yes.
- **Abandoned.** A hypothesis you stopped pursuing (`hypothesis abandon`, with a reason). It stays in the record; nothing is deleted.
- **Family.** A group of related attempts at the same idea. Trials are counted per family, and p-values are adjusted for that count.
- **Trial.** One run of a distinct experiment configuration on real data. Each is written to the ledger before it runs and again when it finishes, failures included. The more trials a family has, the higher the bar for every one of them.
- **Soft cap.** The number of trials in a family (20 by default) past which quantlab stops and asks you before running more.
- **Run.** The stored record of a trial: spec, data snapshot, code version, seed, results. It has an ID such as `T000037`.
- **Variant.** An exploratory change to a strategy (another parameter, another universe). Every distinct variant is a counted trial.

## Data and time

- **Snapshot.** An immutable, content-addressed version of a dataset. A result always names the snapshot it used.
- **Data card.** The description attached to every snapshot: source, licence, coverage, timing rules, known biases.
- **Knowledge time.** When an observation became knowable, as opposed to the date it refers to. A daily close is known after the close, not at midnight before it.
- **Point-in-time view.** The only way research code sees data: everything as it was known at the simulated moment, so nothing from the future can leak in.
- **Look-ahead.** Using information that was not yet knowable at the time of a decision. The point-in-time view prevents it by construction.
- **Survivorship bias.** Testing only on assets that still exist today, which hides the ones that failed. Free equity data has it; data cards say so.
- **Perturbation test.** Change every input after a date and re-run: nothing computed before that date may change.
- **Purging and embargo.** In cross-validation, dropping training rows whose outcomes overlap the test block (purging) or that sit just after it (embargo), so information cannot cross the boundary.

## The holdout

- **Exploration period.** The older part of a dataset, where you develop and test ideas. Every look is counted as a trial.
- **Holdout (lockbox).** The most recent part of a dataset, locked when the data is ingested (by default the most recent 20% of the history or five years, whichever is shorter; `QUANTLAB_HOLDOUT_FRACTION`, `QUANTLAB_HOLDOUT_MAX_YEARS`). Exploration code cannot read it; a backtest that reaches into it is refused.
- **Holdout test.** The one-shot evaluation of a hypothesis on its holdout (`hypothesis holdout H-...`). It re-runs the registered test, unchanged, on data the hypothesis has never seen. Only *promising* hypotheses are eligible, and only you can start it, from the command line: an agent or MCP client can only file a request.
- **Unspent holdout.** A *promising* hypothesis whose holdout test has not been run yet. It is still available, once. Its status is `evaluated`.
- **Spent holdout.** The holdout test has been run. The result is recorded whatever it is, the status becomes `holdout_spent`, and it can never be run again for that hypothesis, because a second look would no longer be a test on unseen data. A changed idea is a new hypothesis, tested from the start; its holdout covers data that a related idea has already seen, so treat its confirmation as weaker.
- **Holdout-exposed.** The holdout range was read for something else before the holdout test (for example by a live forecast, which fits on all the data). The model was frozen before, so the effect is usually small, but the holdout check says so and is weaker for it.

## Testing

- **Baseline (benchmark).** The simple alternative a claim is measured against: buy and hold, a random walk, historical quantiles. Every hypothesis has one; anything more complex must beat it.
- **Primary metric.** The single figure the verdict is decided on, chosen at registration (for example `net_alpha`, `net_sharpe_difference` or `forecast_skill`).
- **Minimum effect (of practical interest).** The smallest effect worth having, stated before testing. A result that is real but smaller than this is *not supported*.
- **Power.** The chance that the test detects the minimum effect if it is really there. Low power means a null result says little.
- **Minimum detectable effect.** The smallest effect the registered test could reliably see on the available data (`hypothesis power`). If it is larger than the minimum effect, a true effect of the size you claimed would likely leave the test *inconclusive*; a true effect at or above the minimum detectable one would still likely be detected. It describes the test, not the result: run this check before spending a trial.
- **Confidence interval (CI).** The range of effects consistent with the data. A 95% interval that includes zero means the test could not tell the effect from nothing.
- **p-value (raw and adjusted).** How surprising the result would be if there were no effect. The adjusted p-value accounts for every trial in the family (Bonferroni by default).
- **Robustness checks.** Planned at registration and run at evaluation: subperiods, doubled and tripled costs, nearby parameters. They can only count against an idea.
- **Net of costs.** After commissions, spreads, and where set, market impact and borrowing. A strategy verdict always is.
- **Forecast skill.** How much a model reduces the average forecasting loss against its benchmark, as a share: 0.05 means 5% lower loss.
- **Diebold-Mariano test.** The test of whether one forecaster's losses are significantly lower than another's.
- **QLIKE.** A loss for variance forecasts that punishes forecasting too little volatility more than too much.

## Verdicts

Computed by fixed rules, never by a language model, and always reported in these exact words. Nothing in quantlab ever says an idea "works".

- **promising.** On exploration data: the test rejects after adjusting for every trial, the estimate exceeds the minimum effect net of costs, and the planned robustness checks passed. Eligible for the holdout test.
- **supported.** Promising, then confirmed on the holdout. If the holdout had low power but its estimate exceeded the minimum effect inside the exploration interval, the confirmation is marked weak.
- **not supported.** The test had enough power and did not reject; or the effect is real but below the minimum effect; or a planned robustness check failed; or the holdout contradicted exploration.
- **inconclusive.** The data could not decide: too little power, a data problem, or a result gross of costs. It is not a failure of the idea.
- **not replicated.** *Not supported*, for a hypothesis that replicates a published claim.
- **Exploration verdict and holdout verdict.** A hypothesis first gets its exploration verdict; spending the holdout gives a final verdict that replaces it.

## Forecasting and the desk

- **Forecast hypothesis.** A claim that one forecasting model beats a benchmark at a horizon (for example, HAR versus the random walk for BTC's 30-day volatility). Its metric is forecast skill.
- **Horizon.** How many bars ahead a forecast looks: 1, 7 or 30 days.
- **Candidate and benchmark.** The model being tested and the simple one it must beat.
- **Desk.** `quantlab ask`: answers a plain question (such as "how volatile will BTC be over the next 30 days?") by finding or drafting the matching forecast hypothesis and making a live forecast with the model the evidence supports: the candidate after *promising* or *supported*, otherwise the benchmark.
- **Live forecast.** A forecast for dates that have not happened yet, made by a frozen model from the latest data (`hypothesis forecast`). It has an ID such as `L4`, scores nothing when made, and is not a trial.
- **Track record.** How live forecasts did once their outcomes became known (`hypothesis track-record`).
- **Independent outcomes.** Daily forecasts 30 days ahead overlap, so they count once per 30 days: about 12 a year. The track record judges on these. Below 30 of them it can catch only forecasts that are badly wrong.
- **Routine.** A set of standing questions asked on a schedule (`scripts/desk_daily.sh`, installed by `scripts/routine.sh`), with an optional Telegram summary. See [`routines.md`](routines.md).
- **Shadow forecast.** A daily live forecast from a hypothesis's candidate model that the desk does not answer with (listed in `desk/shadow.txt`). It is recorded for the track record and never sent, so a model whose holdout was inconclusive keeps a forward record.

## Strategies

- **Signal.** A number per asset per date computed from point-in-time data (momentum, a forecast, your own sandboxed code).
- **Portfolio rule.** How signals become positions (long-short quantiles, sign, volatility targeting).
- **Volatility targeting.** Sizing a position so its forecast volatility hits a target: smaller in storms, larger in calm.
- **Alpha.** The return a strategy earns beyond what its baseline explains (the intercept of a regression on the baseline).

## The agent and its safeguards

- **Agent.** `quantlab chat`: a language model that plans, calls quantlab's tools and explains results. It never computes figures or decides verdicts itself.
- **Grounding check.** Every figure in an agent reply must come from a tool result or a cited source; figures without one are marked `[unverified]`.
- **Lens review.** After a reply that reports a result, three separate reviews (trader, economist, sceptic) look for weaknesses; the agent must answer each serious concern or state it is open.
- **Strategy card.** A structured summary of an idea from a source, with its citation and status, in the knowledge library.
- **Sandbox.** The isolated container in which model-written or custom code runs: no network, no secrets, limited resources, read-only data.
- **MCP.** The Model Context Protocol: how other AI applications use quantlab's tools (`quantlab mcp`).
