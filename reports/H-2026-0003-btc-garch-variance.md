# H-2026-0003: GARCH(1,1) beats the random-walk forecast of 5-day variance for BTC and ETH

**Verdict: promising** (status: evaluated)

This report is evidence about a hypothesis on past data under stated assumptions. It is not investment advice and not a prediction.

## 1. Hypothesis as registered

- Family: `crypto-vol-forecast`
- Kind: forecast hypothesis (statistical skill of one model against a benchmark)
- Claim: For BTCUSDT and ETHUSDT daily bars, a GARCH(1,1) forecast of 5-day realised variance has a mean QLIKE loss at least 20% lower than the random-walk forecast (the last 5 days' realised variance).

- Rationale: Volatility clusters and five squared returns are a noisy estimate of it; a model that pools a longer history should do better. Against it: crypto volatility has jumps and regime changes that a stationary GARCH smooths over.

- Source cards: none
- Primary metric: `forecast_skill` (relative reduction in mean loss versus the benchmark forecast: 1 - mean loss of the model / mean loss of the benchmark)
- Test: `diebold_mariano`, alternative `greater`, significance 0.05 after bonferroni adjustment (raw trial count)
- Minimum effect of practical interest: 0.2 (skill, as a share of the benchmark's mean loss)
- Baseline: random walk, i.e. the previous 5-day realised variance
- Kill criteria: The skill interval includes zero, or the skill is confined to one subperiod.
- Registered at: 2026-12-09T23:38:14.870047+00:00; spec hash `f171128e3f422ba9`

## 2. Data

- Dataset `binance_spot_1d`, snapshot `525179e52b2e4ad8`
- Source: Binance public market-data API (https://data-api.binance.vision/api/v3/klines); licence: Binance market data, subject to Binance's terms of use; cached locally for personal research and not redistributed.
- Coverage: {'instruments': 20, 'first': '2017-08-18T00:00:00+00:00', 'last': '2026-12-09T00:00:00+00:00', 'bars': 55867}
- Exploration period: 2019-01-01 to 2025-01-27
- Holdout starts: 2025-01-28 (set by policy)
- Known limitations: Dataset 'binance_spot_1d' is not survivorship-free (only the requested, currently available pairs; delisted pairs are absent).; Knowledge times in 'binance_spot_1d' are assumed, not observed: bar close plus one minute (the exchange publishes a bar when it closes); Single venue: prices and volumes are Binance's, not a consolidated market.; Volume is in units of the base asset; early history of a pair can be thin.; Markets trade continuously; a daily 'close' is 00:00 UTC by convention.; 4 bars stopped before their scheduled end (exchange outages); kept on the regular grid.

## 3. Method

- Target: `realised_variance` over a horizon of 5 bar(s)
- Models: random_walk (random_walk {}); garch11 (garch11 {})
- Claim under test: `garch11` has a lower mean loss than the benchmark `random_walk`
- Scheme: walk-forward, expanding window, at least 500 bars of history, refit every 21 decision time(s), gap 5 bar(s) between the last training label and the fit
- Score: `qlike` (registered); also scored, as secondary: mse
- Losses are cross-sectional means per period over the cells every model forecast; the test runs on those per-period series
- Test: `diebold_mariano` on the loss differential (benchmark minus model), one-sided. The confidence interval of the skill is a stationary-bootstrap percentile interval of the ratio, resampling both loss series jointly; because the p-value and the interval come from different procedures they can disagree at the margin
- Costs: none. A forecast comparison measures statistical skill, not economic value

## 4. Result (exploration)

- forecast_skill: **0.6281** (95% CI 0.5454 to 0.6984), the share by which the model's mean loss is below the benchmark's
- Test `diebold_mariano_hln`: statistic 5.571, raw p = 0.0000, adjusted p = 0.0000 (bonferroni, 4 trials)
- Family trial count: 4 selection opportunities from 2 distinct spec(s); effective number: 1.00
- How trials were counted: sum over the family's distinct counted specs of the non-benchmark models each contained (one forecast spec with K candidate models is K ways to pick a winner)
- Minimum detectable skill at 80% power: 0.3235 (minimum effect of interest 0.2; power INADEQUATE)
- Observations: 2214 scored periods; run T000020
- Label: forecast comparison: statistical skill on the registered score, not economic value (no trading costs are involved)
- Label: overlapping 5-bar targets: tests use horizon=5

## 5. Secondary metrics and baseline

- qlike.mean_loss.garch11: 0.595647
- qlike.mean_loss.random_walk: 1.601638
- mse.mean_loss.garch11: 0.000191
- mse.mean_loss.random_walk: 0.000306
- mse.skill: 0.374198
- mse.dm_p_better: 0.072985
- loss_diff_mean: 1.005992 (supplementary, not used for the verdict)
- dm_stat_model_minus_benchmark: -5.571462 (supplementary, not used for the verdict)
- dm_p_better: 0.000000 (supplementary, not used for the verdict)
- The baseline is the experiment's benchmark model, walked forward in the same run (T000020) on the same scored cells.

## 6. Robustness

- **subperiods**: passed: positive skill in 3 of 3 subperiods (skill: +0.6193, +0.5949, +0.6596)
- **refit_frequency**: passed: refit every 10: skill +0.6281; refit every 42: skill +0.6278
- **window**: passed: rolling window of 1000 bars: skill +0.6386

## 7. Lens reviews

Not run: this report was produced without the language-model review step.

## 8. Verdict and what would change it

**promising**

- Exploration: primary test rejects after multiple-testing adjustment; estimate exceeds the minimum effect, net of costs; planned robustness checks passed
- The holdout has not been spent. A one-shot holdout evaluation would confirm or contradict this.
- This verdict is about statistical forecasting skill on the registered score. It is not a statement of economic value: no trading rule, cost or capacity is involved.
- Holdout exposure: 0 hypothesis(es) in this family and 0 on this dataset have used the holdout.

## 9. Reproduction

- T000020 [forecast, exploration, finished] spec `6969e390514f91af` snapshot `525179e52b2e4ad8` code `94c6514e3cb3+dirty` seed 0
- T000021 [robustness, exploration, finished] spec `8193aa220b7ac75b` snapshot `525179e52b2e4ad8` code `94c6514e3cb3+dirty` seed 0
- T000022 [robustness, exploration, finished] spec `32f6f7dd4af42e5a` snapshot `525179e52b2e4ad8` code `94c6514e3cb3+dirty` seed 0
- T000023 [robustness, exploration, finished] spec `891dc5229a86a2e4` snapshot `525179e52b2e4ad8` code `94c6514e3cb3+dirty` seed 0
