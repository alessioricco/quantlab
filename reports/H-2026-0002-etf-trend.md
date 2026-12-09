# H-2026-0002: 12-1 month time-series trend across asset-class ETFs

**Verdict: inconclusive** (status: evaluated)

This report is evidence about a hypothesis on past data under stated assumptions. It is not investment advice and not a prediction.

## 1. Hypothesis as registered

- Family: `etf-trend`
- Claim: Across 20 US-listed asset-class and sector ETFs, holding each long or short by the sign of its 12-month return (skipping the last month), rebalanced monthly, earns at least 2% a year more than an equal-weight buy-and-hold of the same ETFs, net of costs.

- Rationale: Time-series momentum (trend following) is reported across futures markets; if it holds it should show in liquid ETFs. Against it: the ETF list was chosen today, and equities rose for most of the sample, so beating buy-and-hold is a high bar.

- Source cards: none
- Primary metric: `net_mean_excess_return` (annualised mean of (strategy net return - baseline net return))
- Test: `stationary_bootstrap`, alternative `greater`, significance 0.05 after bonferroni adjustment (raw trial count)
- Minimum effect of practical interest: 0.02 (annualised)
- Baseline: equal-weight buy and hold of the same 20 ETFs, rebalanced monthly
- Kill criteria: Excess return confidence interval includes zero, or the effect is confined to one subperiod.
- Registered at: 2026-12-09T07:08:01.624065+00:00; spec hash `f3bae0e237426d5c`

## 2. Data

- Dataset `yahoo_daily`, snapshot `799d4770134a34c0`
- Source: Yahoo Finance via the yfinance library; licence: Yahoo Finance terms of service apply (personal use; no redistribution). Cached locally only.
- Coverage: {'instruments': 20, 'first': '2005-01-03T21:00:00+00:00', 'last': '2026-12-08T21:00:00+00:00', 'bars': 108864}
- Exploration period: 2008-01-01 to 2022-07-20
- Holdout starts: 2022-07-21 (set by policy)
- Known limitations: Dataset 'yahoo_daily' is not survivorship-free (only tickers listed today can be requested; delisted companies are missing).; Knowledge times in 'yahoo_daily' are assumed, not observed: session date at 21:00 UTC plus 15 minutes; the source gives no publication time; Yahoo revises and occasionally corrupts history without notice; no second source is cross-checked.; Dividend knowledge time is assumed to be the day before the ex-date.; Volume is consolidated as reported by Yahoo and can be revised.

## 3. Method

- Signal: `momentum` {'lookback': 252, 'skip': 21}, transform `none`
- Portfolio: `sign`, gross exposure 1.0, rebalance every 21 bar(s)
- Execution: decisions executed 1 bar(s) later at the close
- Costs: commission 1.0 bps, half-spread 2.0 bps, impact coefficient 0.0, borrow 50.0 bps/yr, financing 0.0 bps/yr

## 4. Result (exploration)

- net_mean_excess_return: **-0.0431** (95% CI -0.1231 to 0.0380), annualised
- Test `stationary_bootstrap_t_mean`: statistic -1.010, raw p = 0.8431, adjusted p = 0.8431 (bonferroni, 1 trials)
- Family trial count: 1 distinct; effective number: n/a
- Minimum detectable effect at 80% power: 0.1055 (minimum effect of interest 0.02; power INADEQUATE)
- Observations: 3662 at 252 per year; run T000003

## 5. Secondary metrics and baseline

- net_sharpe: 0.2355
- net_max_drawdown: 0.3814
- turnover_ann: 3.1000
- probabilistic_sharpe: 0.8142 (supplementary, not used for the verdict)
- Baseline run T000002: net annual return 0.0706, Sharpe 0.4779

## 6. Robustness

- **subperiods**: FAILED: claimed sign in 1 of 3 subperiods (estimates: -0.0633, +0.0030, -0.0692)
- **cost_stress**: FAILED: 1x costs: -0.0431; 2x costs: -0.0455; 3x costs: -0.0478; no break-even found
- **parameter_neighbourhood**: FAILED: 0% of 4 neighbouring parameter sets keep the claimed sign (estimates -0.0556 to -0.0345)

## 7. Lens reviews

Not run: this report was produced without the language-model review step.

## 8. Verdict and what would change it

**inconclusive**

- Exploration: the primary test did not reject, but it lacked the power to detect the minimum effect
- Holdout exposure: 0 hypothesis(es) in this family and 0 on this dataset have used the holdout.

## 9. Reproduction

- T000003 [backtest, exploration, finished] spec `0508805b1b9ba75c` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
- T000004 [robustness, exploration, finished] spec `42b8a575447f8973` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
- T000005 [baseline, exploration, finished] spec `4d5b0cd75b778fed` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
- T000006 [robustness, exploration, finished] spec `7e03c2145ab18168` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
- T000007 [baseline, exploration, finished] spec `66bbf19641475437` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
- T000008 [robustness, exploration, finished] spec `c3d7fb182c712ae7` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
- T000009 [robustness, exploration, finished] spec `9da4c44223fbd486` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
- T000010 [robustness, exploration, finished] spec `e3f44d8dff57aed4` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
- T000011 [robustness, exploration, finished] spec `7c8e66804b1d540f` snapshot `799d4770134a34c0` code `c43a81cced38+dirty` seed 0
