# 0011 The research desk: a fixed workflow behind plain questions

Date: 2026-12-11
Status: accepted (the user asked for the desk and chose `quantlab ask` as its front door on 2026-12-10)

## Context

The user wants to ask simple questions ("how likely is BTC to be above X in N days, with probabilities?") and have quantlab do the quant work, write a report and answer in plain words. The chat agent can already call every tool, but it has never been evaluated well (docs/manual.md, "Honest limits"): left to plan, a model can pick experiments, keep trying until something looks good, or state figures it did not compute.

## Decision

- **The workflow is code** (`quantlab.research.desk`), not a model's plan. The same question always maps to the same test.
- **One fixed test per question kind:**
  - price distribution: `fhs_ewma` against `historical_quantiles` on `return_quantiles`, `quantile_score`, minimum effect 1%;
  - volatility: `har` against `random_walk` on `realised_variance`, `qlike`, 5% (`garch11` since 2026-12-14; see the addendum).
  Each runs on the dataset's exploration period, expanding window, `min_train` 500, refit every 21 bars. The candidates are standard, published methods (filtered historical simulation, Barone-Adesi et al. 1999; HAR, Corsi 2009). Searching for the best model is left to `quantlab forecast`, where every spec is a counted trial.
- **A family per question** (`desk-<dataset>-<instrument>-<kind>`), so one asset's desk questions do not raise the bar for unrelated research, while repeated questions are counted once. An identical earlier hypothesis is reused, so asking again spends no trial.
- **Nothing is registered or run without the user's yes**, given after a proposal showing the claim, the power estimate and the cost.
- **The forecast comes from the model the evidence supports:** the candidate when the verdict is *promising* or *supported*, otherwise the benchmark. This needed `live_forecast(model=...)`, restricted to the hypothesis's candidate or benchmark (both frozen).
- **The answer is composed by code** from recorded figures. A model may reword it, and the rewording is used only if it passes the grounding check; probabilities outside the outermost forecast quantiles are stated as bounds.
- **Calibration claims respect overlap:** the answer reports the tested interval coverage; it says the gap is statistically clear only at a one-bar horizon, and otherwise says the check is rough.

## Alternatives considered

- **Let the chat agent run the workflow.** Rejected for now: unevaluated planning, and figures could only be checked after the fact.
- **Try several candidates and keep the best.** Rejected: that is model search, which belongs in counted experiments, not behind a question.
- **One family for all desk questions.** Rejected: unrelated assets would raise each other's multiple-testing bar.

## Consequences

- Answers are reproducible and auditable: each has a hypothesis ID, an evaluation run ID and a live-forecast ID.
- With the default 1% minimum effect, many desk tests at long horizons will be *inconclusive*; the answer then uses the historical distribution and says so. Changing the templates changes the experiment hash, so earlier desk hypotheses stop being reused; record such a change in this ADR.
- Not built: an MCP tool for the desk, and direction questions with their own model (direction is answered from the distribution). The daily routine (`scripts/desk_daily.sh`, a launchd template) and the live track record were added on 2026-12-12; the routine lives outside quantlab and only calls its command line, with no input, so it can never register anything.

## Addendum 2026-12-14: the volatility candidate is GARCH(1,1)

The user chose to switch the desk's volatility candidate from `har` to `garch11` (Bollerslev 1986), keeping the benchmark, target, score and 5% minimum effect.

- **Why this is not model search behind a question.** The choice rests on counted, pre-registered evidence outside the desk: GARCH(1,1) beat the random walk for 5-day realised variance with verdict *supported* on three spent holdouts (H-2026-0003, BTC and ETH; H-2026-0012, 20 ETFs; H-2026-0014, SOL/USDT and XRP/USDT). HAR's only desk holdout (H-2026-0007, BTC 30-day) was *inconclusive*. Each desk question is still tested on its own, with its own trial, at its own horizon: the evidence is at 5 bars, and nothing here assumes it carries over to 30.
- **Consequence for reuse.** The template change changes the experiment hash, so earlier HAR desk hypotheses (H-2026-0007) are no longer reused: the next volatility question needs a new GARCH hypothesis, one counted trial in the same `desk-<dataset>-<instrument>-volatility` family, after the user's yes. HAR keeps its forward record as a shadow forecast.
- **Not changed:** the distribution template, and the power estimate's reference pairs (ADR 0012), which do not depend on the candidate.
