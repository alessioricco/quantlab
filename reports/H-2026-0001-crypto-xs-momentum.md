# H-2026-0001: Cross-sectional 30-day momentum among large crypto pairs

**Verdict: inconclusive** (status: evaluated)

This report is evidence about a hypothesis on past data under stated assumptions. It is not investment advice and not a prediction.

## 1. Hypothesis as registered

- Family: `crypto-xs-momentum`
- Claim: Among 20 large Binance USDT pairs, a weekly-rebalanced long-short portfolio that buys the top quarter and shorts the bottom quarter by 30-day return (skipping the last day) has an annualised net Sharpe ratio of at least 0.5 after fees, spread and borrow costs.

- Rationale: Momentum is documented across asset classes; in crypto it may reflect slow diffusion of attention. Against it: a universe chosen today (survivors), and high shorting costs.

- Source cards: none
- Primary metric: `net_sharpe` (annualised Sharpe ratio of strategy net returns (benchmark: zero))
- Test: `stationary_bootstrap`, alternative `greater`, significance 0.05 after bonferroni adjustment (raw trial count)
- Minimum effect of practical interest: 0.5 (annualised)
- Baseline: zero (cash); the strategy is market-neutral
- Kill criteria: Sharpe confidence interval includes zero, or the effect is confined to one subperiod.
- Registered at: 2026-12-09T07:09:21.166676+00:00; spec hash `942aba330871194a`

## 2. Data

- Dataset `binance_spot_1d`, snapshot `525179e52b2e4ad8`
- Source: Binance public market-data API (https://data-api.binance.vision/api/v3/klines); licence: Binance market data, subject to Binance's terms of use; cached locally for personal research and not redistributed.
- Coverage: {'instruments': 20, 'first': '2017-08-18T00:00:00+00:00', 'last': '2026-12-09T00:00:00+00:00', 'bars': 55867}
- Exploration period: 2018-06-01 to 2025-01-27
- Holdout starts: 2025-01-28 (set by policy)
- Known limitations: Dataset 'binance_spot_1d' is not survivorship-free (only the requested, currently available pairs; delisted pairs are absent).; Knowledge times in 'binance_spot_1d' are assumed, not observed: bar close plus one minute (the exchange publishes a bar when it closes); Single venue: prices and volumes are Binance's, not a consolidated market.; Volume is in units of the base asset; early history of a pair can be thin.; Markets trade continuously; a daily 'close' is 00:00 UTC by convention.; 4 bars stopped before their scheduled end (exchange outages); kept on the regular grid.

## 3. Method

- Signal: `momentum` {'lookback': 30, 'skip': 1}, transform `none`
- Portfolio: `long_short_quantile`, gross exposure 1.0, rebalance every 7 bar(s)
- Execution: decisions executed 1 bar(s) later at the close
- Costs: commission 7.5 bps, half-spread 5.0 bps, impact coefficient 0.0, borrow 1000.0 bps/yr, financing 0.0 bps/yr

## 4. Result (exploration)

- net_sharpe: **0.6579** (95% CI -0.1738 to 1.5080), annualised
- Test `stationary_bootstrap_t_sharpe`: statistic 1.623, raw p = 0.0615, adjusted p = 0.1229 (bonferroni, 2 trials)
- Family trial count: 2 distinct; effective number: n/a
- Minimum detectable effect at 80% power: 1.1077 (minimum effect of interest 0.5; power INADEQUATE)
- Observations: 2433 at 365 per year; run T000013

## 5. Secondary metrics and baseline

- net_sharpe: 0.6579
- net_max_drawdown: 0.5348
- turnover_ann: 41.3557
- probabilistic_sharpe: 0.9519 (supplementary, not used for the verdict)

## 6. Robustness

- **subperiods**: passed: claimed sign in 3 of 3 subperiods (estimates: +1.5880, +0.1304, +0.3539)
- **cost_stress**: passed: 1x costs: +0.6579; 2x costs: +0.3761; 3x costs: +0.0958; break-even at about 3.3x costs
- **parameter_neighbourhood**: passed: 100% of 2 neighbouring parameter sets keep the claimed sign (estimates +0.6263 to +0.6937)

## 7. Lens reviews

Not run: this report was produced without the language-model review step.

## 8. Verdict and what would change it

**inconclusive**

- Exploration: the primary test did not reject, but it lacked the power to detect the minimum effect
- Holdout exposure: 0 hypothesis(es) in this family and 0 on this dataset have used the holdout.

## 9. Reproduction

- T000014 [robustness, exploration, finished] spec `fd896febb1b53425` snapshot `525179e52b2e4ad8` code `c43a81cced38+dirty` seed 0
- T000015 [robustness, exploration, finished] spec `669e6b4cebc7af6a` snapshot `525179e52b2e4ad8` code `c43a81cced38+dirty` seed 0
- T000016 [robustness, exploration, finished] spec `f3bd11684e535ec9` snapshot `525179e52b2e4ad8` code `c43a81cced38+dirty` seed 0
- T000017 [robustness, exploration, finished] spec `1467a4cee7f860cd` snapshot `525179e52b2e4ad8` code `c43a81cced38+dirty` seed 0
