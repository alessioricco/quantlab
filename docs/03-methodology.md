# 03 Research methodology

This doc defines how the system reaches conclusions. It is written first and read first because the rest of the design exists to enforce it.

## The problem being solved

Given enough attempts, a backtest that looks excellent is easy to produce from pure noise. Published anomalies shrink out of sample and after publication. Most things that can go wrong in quantitative research make results look better, and a language-model agent that can generate and test variants quickly will find spurious patterns faster than a person can. The methodology below is a set of mechanical safeguards so that a result labelled "supported" means something.

## Lifecycle of a hypothesis

```
idea ─▶ draft ─▶ registered ─▶ exploring ─▶ evaluated (exploration) ─▶ holdout spent ─▶ verdict
          │                        │                 │
          └── abandoned ◀──────────┴─────────────────┘   (abandonment is recorded, never deleted)
```

1. **Idea.** From the user, a strategy card, or the agent's own suggestion. Free text.
2. **Draft.** The agent writes a hypothesis specification (below) and the lenses critique it: is it falsifiable, is the test appropriate, is there an economic rationale, what data does it need.
3. **Registered.** The user confirms. The spec is frozen and time-stamped. From here, the primary metric, test, and success criterion cannot be edited; a change of mind is a new hypothesis in the same family, linked to the old one.
4. **Exploring.** Trials run on the exploration period. Variants are allowed and each is a counted trial.
5. **Evaluated.** The registered primary test is computed on exploration data with multiple-testing adjustment for the family's trial count. Outcome: promising, not supported, or inconclusive.
6. **Holdout.** Only for a promising hypothesis, only on the user's explicit instruction, once. The exact configuration frozen at step 5 is run on the lockbox period.
7. **Verdict.** Supported, not supported, inconclusive, or not replicated, with a written report.

## Hypothesis specification

```yaml
id: H-2026-0042
family: short-term-reversal
title: Reversal is stronger following high-volume days
claim: >
  Among liquid US equities, the 5-day reversal effect is larger for stocks whose
  prior-day volume exceeded twice their 20-day average.
source_cards: [SC-0113, SC-0127]          # where the idea came from; may be empty
rationale: Liquidity provision is compensated more when inventory pressure is high.
kind: strategy | forecast | relationship
universe: { dataset: us_equities_daily, filter: "top 1000 by 60d median dollar volume, price > 5" }
exploration_period: [2000-01-01, 2019-12-31]
holdout_period: [2020-01-01, 2025-12-31]    # assigned by the lockbox policy, not chosen per hypothesis
experiment: { ...an experiment spec... }
primary_metric: net_annualised_alpha_vs_baseline   # exactly one
baseline: plain 5-day reversal on the same universe
test: stationary_bootstrap_difference              # exactly one
alternative: greater
significance: 0.05                                 # applied after multiple-testing adjustment
minimum_effect: 0.02                               # smallest effect of practical interest (2% a year)
costs: { model: spread_plus_impact, params: {...} }
secondary_metrics: [sharpe, max_drawdown, turnover, capacity_estimate]
robustness_plan: [subperiods, universe_variants, parameter_neighbourhood, cost_stress]
kill_criteria: Net alpha confidence interval includes zero, or effect confined to one subperiod.
```

A hypothesis of `kind: forecast` takes a forecast spec with exactly two models (the benchmark and the candidate), names one `model` and one `score`, and uses `primary_metric: forecast_skill` (one minus the model's mean loss over the benchmark's) with `test: diebold_mariano` or `stationary_bootstrap`. Its minimum effect is in skill units, its robustness checks are `subperiods`, `refit_frequency` and `window`, and its verdict is about statistical skill, not economic value.

Rules:

- One primary metric and one test. Secondary metrics are reported and never promoted to primary after the fact.
- A minimum effect of practical interest is required. A tiny but "significant" effect is reported as below the threshold of interest.
- A baseline is required. The claim is always relative to something simple.
- The spec validator rejects vague claims: the claim must be expressible as a comparison computable from the experiment's outputs.

## The trial ledger

An append-only table. One row per execution of any experiment on real (non-synthetic) data.

Fields: trial ID, time, hypothesis ID and family (or `adhoc` with a family assigned by the agent from the experiment's content), full spec and its hash, data snapshot, period touched, code version, seed, status (started, finished, failed, cancelled), headline results, who initiated (user, agent, MCP client).

Rules:

- The ledger row is written with status `started` before the engine is invoked. Failures and cancellations stay in the ledger.
- Runs on synthetic data are recorded separately and do not count toward trial totals.
- **Family trial count** is the number of distinct spec hashes executed in a family. It feeds the multiple-testing adjustments. Re-running an identical spec does not add to it.
- **Effective number of trials:** variants in a family are correlated, so the raw count overstates independence. Estimate the effective number from the correlation of the variants' return or loss series (for example by clustering or an average-correlation formula), report both, and use the method stated in the hypothesis for the adjustment. Default to the raw count when in doubt; it is the conservative choice.
- The agent shows the family trial count whenever it reports a result, and when a family passes a soft cap (default 20 distinct trials) it stops and discusses with the user whether further variation is research or fishing.
- Nothing deletes ledger rows. The database user for normal operation has no delete permission on this table if the storage engine allows it; otherwise a test asserts no code path issues a delete.

## The lockbox

- A global policy sets the holdout boundary per dataset, by default the most recent 20 percent of history or five years, whichever is shorter. It is chosen once, recorded, and moved only forward by an explicit, logged user action (which also retires hypotheses whose holdout has been partly exposed).
- The point-in-time API refuses any read that touches the holdout range unless the caller holds a **holdout token**.
- A token is issued by `research.lockbox.open(hypothesis_id)` only when: the hypothesis is registered and evaluated as promising; the experiment spec hash equals the one frozen at evaluation; no token was ever issued for this hypothesis; and the request carries the user's explicit confirmation (in chat, a confirmation prompt; over MCP, a confirmation argument that the server will not accept from the agent's own turn tool).
- The token is single-use and bound to one job. The result is recorded whatever it is.
- **Holdout exposure accounting:** each use of the holdout slightly contaminates it for related ideas. The ledger tracks the number of holdout evaluations per family and per dataset, and the report states it. When many hypotheses in one family have spent holdout, the agent says the holdout's evidential value for that family is reduced.
- Summary statistics, charts, or exports of holdout-period data are also blocked in exploration mode. The agent cannot "just look".
- Data for the holdout period is still ingested and stored, so it can be used when the boundary moves forward.

## Bias controls and where they are enforced

| Bias | Control | Enforced in |
|---|---|---|
| Look-ahead | Point-in-time API; signals computed from a clock-bound handle; execution lag convention | `data`, `engines/backtest` |
| Survivorship | Universes built from point-in-time membership including delisted names; datasets declare whether they are survivorship-free and the agent states it when they are not | `data` |
| Data snooping / multiple testing | Trial ledger; deflated and adjusted statistics; reality-check style tests across a family | `research`, `engines/stats` |
| Overfitting of parameters | Purged and embargoed cross-validation; walk-forward; parameter-neighbourhood robustness | `engines/stats`, `engines/forecast` |
| Leakage through overlapping labels | Purging and embargo sized to the label horizon | `engines/stats` |
| Ignoring costs | A cost model is mandatory in strategy specs; zero-cost results are labelled gross and cannot support a verdict | `engines/backtest`, `research` |
| Unrealistic fills | Trade at the next bar after the signal by default; volume participation limits; no trading on days without prices | `engines/backtest` |
| Non-stationarity | Subperiod and regime breakdowns in every report | `research` |
| Selection of start and end dates | Periods come from policy, not chosen per run; subperiod results shown | `research` |
| Data errors | Dataset validation on ingest; outlier and stale-price flags; results recomputed with flagged observations removed as a robustness check | `data`, `research` |
| Publication bias in sources | Strategy cards record sample period and whether independent or post-publication evidence exists; prior scepticism is stated | `knowledge` |
| Narrative fallacy by the language model | Grounding check; sceptic lens; fixed verdict vocabulary | `agent` |

## Statistical toolkit

Implement each from its primary source, cite it in the module, and test it per `09-testing.md`. The list is the intended set; add others by the same process.

**Inference on returns and differences**
- Heteroskedasticity- and autocorrelation-consistent standard errors (Newey and West).
- Stationary block bootstrap (Politis and Romano) for confidence intervals of Sharpe ratio, mean return, alpha, and differences between strategies; automatic block-length selection.
- Sharpe ratio inference accounting for non-normality and serial correlation (Lo; Opdyke; Ledoit and Wolf for comparing two Sharpe ratios).

**Multiple testing and selection**
- Probabilistic and deflated Sharpe ratio (Bailey and López de Prado).
- Reality check and superior predictive ability tests for the best of many strategies against a benchmark (White; Hansen).
- False discovery rate control (Benjamini and Hochberg; Benjamini and Yekutieli for dependence).
- Probability of backtest overfitting via combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado, Zhu).
- A stricter default significance hurdle for new return predictors, following the argument in Harvey, Liu, and Zhu; configurable.

**Validation schemes**
- Walk-forward (expanding and rolling) with a gap equal to the forecast horizon.
- Purged k-fold and combinatorial purged cross-validation with embargo (López de Prado).

**Forecast comparison**
- Proper scoring rules: squared and absolute error for point forecasts; pinball loss for quantiles; log score and continuous ranked probability score for distributions.
- Diebold–Mariano test with the small-sample correction of Harvey, Leybourne, and Newbold; Clark–West for nested models; Giacomini–White for conditional predictive ability.
- Model confidence set (Hansen, Lunde, Nason).
- Calibration diagnostics: probability integral transform histograms and tests, coverage of prediction intervals, reliability curves for probability forecasts.
- Out-of-sample R-squared against the historical-mean benchmark (Campbell and Thompson), and economic value measures where relevant.

**Power**
- Before running a test, estimate by simulation the smallest effect it could detect with the available sample at the chosen significance. If the minimum effect of interest is below that, tell the user the test is likely to be inconclusive before spending trials.

## Verdict rules

Computed by `research.verdict`, not chosen by the language model.

- **Promising:** on exploration data, the primary test rejects at the registered significance after adjustment for the family's trial count; the point estimate exceeds the minimum effect; net of costs; no robustness check in the plan fails in a way the kill criteria name.
- **Supported:** promising, and the frozen configuration on the holdout has a point estimate above the minimum effect with the same sign, and the holdout test rejects at the registered significance (unadjusted, since it is a single pre-specified test), or, where holdout power is low, the holdout estimate lies inside the exploration confidence interval and the report says confirmation is weak.
- **Not supported:** the primary test does not reject and the test had adequate power for the minimum effect; or holdout contradicts exploration.
- **Inconclusive:** the test did not reject and power was inadequate; or data problems prevent a conclusion.
- **Not replicated:** for hypotheses derived from a published claim, "not supported" is reported under this label with the differences in data, period, and construction listed.

## What a result report contains

Every report, whether rendered in chat or exported, has the same sections so that nothing can be left out by eloquence:

1. Hypothesis as registered, with source cards.
2. Data: datasets, snapshot, period, universe size over time, known limitations.
3. Method: experiment spec summary, costs, test.
4. Result: primary metric with confidence interval, test statistic, raw and adjusted p-values, family trial count and effective count, minimum detectable effect.
5. Secondary metrics and baseline comparison.
6. Robustness: each planned check with its outcome.
7. Lens reviews: trader, economist, sceptic, each with points raised and how they were addressed or left open.
8. Verdict and what would change it.
9. Reproduction: run IDs, spec hash, snapshot, code version, seed.

## Synthetic data first

Before any method is trusted on real data it is exercised on synthetic markets where the truth is known: pure noise (should find nothing at the stated error rate), noise with a planted effect of known size (should find it at the predicted power), and noise with deliberately planted traps (a feature that leaks the future, a universe with survivorship, a structural break). The same generators are available to the user as a "known-truth" sandbox for checking their own ideas and for demonstrating how easily noise is overfit.
