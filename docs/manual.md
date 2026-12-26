# The quantlab manual

*A research instrument for people who would rather know than hope.*

---

## Before anything else: what this is for

Financial data is the most generous liar you will ever meet. Give it enough attempts and it will hand you a backtest with a beautiful equity curve, a forecasting model that "beats the market", a factor that "works". Almost all of these are artefacts of searching. The search is invisible in the final chart, so the chart looks like a discovery.

quantlab is built around one idea: **the number of things you tried is part of the result.** It records every attempt and keeps the most recent data locked away until you commit to a claim. It makes you say in advance what would count as success, and it adjusts the evidence for everything you looked at along the way. Then it tells you, in plain words, whether the idea survived.

It will often tell you "inconclusive". That is not a failure of the tool. It is what it costs to stop fooling yourself, and it is cheaper than finding out with real money.

What quantlab is:

- a **laboratory** for testing trading strategies and forecasting models on historical market data;
- a **notebook that cannot be edited after the fact**: hypotheses are frozen at registration, the trial ledger is append-only, results are reproducible from their recorded inputs;
- a **toolset** that people and AI agents can use through a command line, a chat agent or the Model Context Protocol.

What it is not:

- it does not place trades and has no broker connection;
- it does not give investment advice or tell you what to buy;
- it does not predict the future; it weighs evidence about the past under stated assumptions.

**The quickest way in** is to ask a question in plain words:

```bash
uv run quantlab ask "How likely is BTC to be above 100k in 30 days?"
```

quantlab turns the question into a test, asks before registering it, runs it, forecasts with the model the evidence supports, writes a report folder and answers in plain words, saying how far the answer can be trusted. See [section 11.1](#111-the-research-desk-quantlab-ask).

---

## Contents

1. [The ten-minute story](#1-the-ten-minute-story)
2. [How quantlab thinks](#2-how-quantlab-thinks)
3. [Installing and where your record lives](#3-installing-and-where-your-record-lives)
4. [Data](#4-data)
5. [Testing a trading idea](#5-testing-a-trading-idea)
6. [Testing a forecasting model](#6-testing-a-forecasting-model)
7. [The simulation lab](#7-the-simulation-lab)
8. [Reports, reproduction and backup](#8-reports-reproduction-and-backup)
9. [Your own code, safely](#9-your-own-code-safely)
10. [The knowledge library](#10-the-knowledge-library)
11. [Agents: the desk, chat and MCP](#11-agents-the-desk-chat-and-mcp)
12. [What quantlab refuses to do, and why](#12-what-quantlab-refuses-to-do-and-why)
13. [Honest limits](#13-honest-limits)
14. [Command reference](#14-command-reference)
15. [Glossary](#15-glossary)

Every output quoted in this manual was produced by the commands shown, run on 10 December 2026 against quantlab 0.2.0 (`quantlab version` prints yours), in a throwaway research home. Where your numbers differ, yours are the ones that count.

---

## 1. The ten-minute story

The fastest way to understand quantlab is to watch it find something real, then watch it refuse to be fooled. We use a synthetic market where we know the truth, because that is the only place where you can check that a method works.

Use a throwaway home so this does not mix with real research:

```bash
export QUANTLAB_HOME="$(mktemp -d)"
```

### Act 1: a world with a secret

```bash
uv run quantlab data synth planted --seed 11 --params '{"ic": 0.05}'
```

```text
dataset syn_planted snapshot 2acc4cecdebe45b1; holdout starts 2004-08-07
ground truth: {'generator': 'planted_signal', 'seed': 11, 'ic': 0.05, 'half_life': 5.0, 'vol': 0.01,
'feature': 'signal', 'horizon_bars': 1}
```

Fifty assets and 1,500 trading days. A feature called `signal` predicts the next day's return with a cross-sectional correlation of 0.05, which is weak, as real signals are. Note the second half of the first line: **the holdout starts on 2004-08-07.** Every bar from that date on is now locked. No exploratory code can read it.

### Act 2: say what you believe, before you look

The claim lives in [`examples/planted_hypothesis.yaml`](../examples/planted_hypothesis.yaml): a long-short quintile portfolio on the feature earns **at least 5% a year more** than equal-weight, net of costs, tested with a stationary bootstrap at 5% significance, with two planned robustness checks.

```bash
uv run quantlab hypothesis draft examples/planted_hypothesis.yaml
uv run quantlab hypothesis power H-2026-0001
```

```text
drafted H-2026-0001 in family 'planted-signal'
minimum detectable effect: 0.0248 (annualised), minimum effect of interest: 0.0500, observations: 1195
```

Before spending anything, quantlab asks: *could this test even see the effect you care about?* Here it could detect about 2.5% a year, below the 5% that matters, so the test is worth running. When the answer is no, you find out now, instead of after a long and expensive "inconclusive". A "no" is about an effect of the size you claimed, not a forecast of the result: `power` then says that a true effect at or above the minimum detectable one would still likely be detected. A test that can only see large effects is still worth running when you have reason to expect a large one, but a small true effect would leave it inconclusive.

```bash
uv run quantlab hypothesis register H-2026-0001 --yes
```

```text
registered H-2026-0001 at 2026-12-10T17:35:05.063165+00:00
```

Registration freezes the claim, the metric, the test and the success threshold. A change of mind is allowed, but it becomes a new, linked hypothesis. The old one stays in the record.

### Act 3: explore, and pay for it

You are curious about a variant. Fine, but it counts:

```bash
uv run quantlab hypothesis variant H-2026-0001 examples/planted_variant.yaml
```

```text
run T000002
  net_ann_return: 0.0983
  net_sharpe: 3.8852
  ...
family 'planted-signal' now has 1 distinct trials
```

Now evaluate the registered experiment:

```bash
uv run quantlab hypothesis evaluate H-2026-0001
```

```text
net_mean_excess_return: 0.1217 (95% CI 0.0831 to 0.1623); raw p 0.0005, adjusted p 0.0010 over 2 trials; run T000003
  robustness subperiods: passed: claimed sign in 3 of 3 subperiods (estimates: +0.0971, +0.1199, +0.1480)
  robustness cost_stress: passed: 1x costs: +0.1217; 2x costs: +0.0993; 3x costs: +0.0769; break-even at about 6.4x costs
verdict: promising
```

Read the middle of the first line: **"adjusted p 0.0010 over 2 trials".** Your one curious variant doubled the p-value. It did not matter here because the effect is strong. With a weak effect and twenty variants, it decides everything.

### Act 4: one shot at the truth

Only a *promising* hypothesis may open the lockbox, only once, and only with your explicit confirmation:

```bash
uv run quantlab hypothesis holdout H-2026-0001 --yes
```

```text
holdout 2004-08-07 to 2005-09-30: estimate 0.1872 (95% CI 0.1122 to 0.2614), p 0.0005; run T000008
verdict: supported
```

Try again:

```text
error: holdout evaluation refused for H-2026-0001: the holdout has already been spent for this hypothesis
```

The verdict is **supported**: found on exploration data, then confirmed on data that no decision had touched.

### Act 5: try to cheat

Copy the variant and stretch its period into the locked years:

```bash
sed 's/2004-08-01/2030-01-01/' examples/planted_variant.yaml > peek.yaml
uv run quantlab backtest peek.yaml --family peek
```

```text
error: read of 'syn_planted' up to 2030-01-01T00:00:00+00:00 touches the holdout range, which starts
2004-08-07T11:24:00+00:00. Exploration code cannot read it; a holdout evaluation needs a registered, promising
hypothesis and the user's explicit one-shot approval.
```

And the attempt is on the record:

```text
$ quantlab trials --family peek
│ T000010 │ peek   │ backtest │ exploration │ failed │ ...
```

That is the whole product in five acts: **state the claim, check you can see it, count every look, lock the future, report what survived.**

---

## 2. How quantlab thinks

### The lifecycle of an idea

```mermaid
flowchart LR
    D[draft] -->|power check| R[registered]
    R -->|variants, each counted| R
    R -->|evaluate once| E{exploration verdict}
    E -->|promising| H[holdout, once, with your approval]
    E -->|inconclusive / not supported| X[recorded and closed]
    H --> S[supported or not supported]
```

### Five rules that do the heavy lifting

**1. Nothing reads the future.** All market data reaches strategies and models through a *point-in-time* view: at simulated time *t*, only what was knowable at *t* exists. Each observation carries the time it became known, not just the date it refers to. A model asking for tomorrow's price gets nothing, not a subtle leak. This is enforced by construction, and a *perturbation test* checks every built-in model: change all data after a date, and nothing computed before that date may change by a single bit.

**2. Every attempt is a row in the ledger.** Before an experiment runs, a row is written to the trial ledger with status `started`. It is closed as `finished`, `failed` or `cancelled`. Rows cannot be deleted or rewritten; the database refuses. Re-running an identical spec in the same family returns the stored result instead of counting twice.

**3. The trial count is an input to the statistics.** A family's p-values are adjusted (Bonferroni by default) for the number of distinct things tried in it. The family also has a soft cap: at 20 distinct trials, quantlab stops and asks whether this is still research or has become fishing. Trials on synthetic data are counted apart from trials on real data, so testing on a synthetic world never uses up a real family's budget. The `family_summary` tool says which of the two counts it gives and also gives the other (`synthetic`, `other_data_trials`), with a note when its own count is 0 but the other is not.

**4. The future is a lockbox.** Each dataset's most recent stretch (20% of its history, at most five years) is locked when it is first ingested. Exploration cannot read it. A hypothesis can use it once, after a promising exploration verdict, with your explicit approval. Agents and MCP clients can only *ask*.

**5. Costs are not optional.** A hypothesis with zero costs, or one that trades on the same close it decides on, cannot be registered.

### What the verdicts mean

| Verdict | Meaning |
|---|---|
| **promising** | On exploration data the registered test rejects after adjusting for every trial in the family, the estimate exceeds the minimum effect net of costs, and no planned robustness check failed. The holdout has not been spent. |
| **supported** | Promising, and confirmed on the holdout by the same pre-specified test. |
| **not supported** | The test had the power to see the effect and did not; or the effect is real but too small to matter; or a robustness check failed; or the holdout contradicts exploration. |
| **inconclusive** | The test could not have detected the effect of interest, or the data do not allow a conclusion. |
| **not replicated** | "Not supported", for a hypothesis taken from a published claim. |

quantlab never says an idea "works" or "is profitable". It reports how strong the evidence is, and under which assumptions.

---

## 3. Installing and where your record lives

You need macOS or Linux, [uv](https://docs.astral.sh/uv/), and optionally Docker for the sandbox.

```bash
make setup        # installs dependencies and pre-commit hooks
make check        # lint, types, architecture contracts, about 1,300 fast tests
```

On Apple Silicon, if polars warns about CPU features, your Python is running under Rosetta:

```bash
export UV_PYTHON=cpython-3.13-macos-aarch64-none
make setup
```

**Your research record** (data snapshots, the trial ledger, hypotheses, run artefacts and reports) lives in the directory named by `QUANTLAB_HOME`. Use a throwaway home for experiments and a permanent one for real research:

```bash
export QUANTLAB_HOME="$PWD/.quantlab"
uv run quantlab status
```

Configuration defaults (significance, soft cap, holdout share, spend limits for hosted models) are listed in `.env.example`.

---

## 4. Data

### Datasets and snapshots

Every ingest creates an immutable, content-addressed **snapshot** with a **data card**: the source, licence terms, how publication times were set, survivorship status and known issues. Runs point at the snapshot they used. The same spec on a new snapshot is a new trial.

```bash
uv run quantlab data list
uv run quantlab data card <dataset>
```

### Sources

| Command | What | Notes |
|---|---|---|
| `data synth <world> --seed N` | Synthetic markets with known truth | Nine generators, below |
| `data fdata binance:BTCUSDT:1d binance:ETHUSDT:1d` | Bars from FinancialData, the owner's market-data warehouse (read-only, `FD_DATA_ROOT`) | Instruments are `source:symbol` (`binance:BTCUSDT`); bars keyed on FinancialData's `close_time`. Its own dataset (`fd_<source>_<tf>`) and holdout. See below |
| `data french [--frequency monthly] [--prices]` | Fama/French US research factors | For factor attribution; values are today's revision and publication times are assumed (see the data card). `--prices` also registers the daily factors as price indices (`french_factor_prices_daily`, from 1926), so a strategy can hold them; that dataset treats each value as known at the close |

#### FinancialData: market data from the owner's warehouse

FinancialData is a separate project that downloads, stores and checks market data; quantlab reads it and never writes to it. Install it once next to this repo (`../FinancialData`, then `make setup`, which adds the `fdata` extra when the checkout is there) and put the warehouse path in `.env` as `FD_DATA_ROOT`. Name each series as `SOURCE:SYMBOL:TF`, the symbol as the source writes it:

```bash
uv run quantlab data fdata binance:BTCUSDT:1d binance:ETHUSDT:1d     # dataset fd_binance_1d
uv run quantlab data fdata yahoo:^GSPC:1d yahoo:^IXIC:1d             # dataset fd_yahoo_1d
uv run quantlab data fdata --dataset-id fd_binance_1d                # refresh the series it has
```

- **Instruments are `source:symbol`**: `binance:BTCUSDT` and `coinbase:BTC-USD` are two instruments, because the same market on two exchanges trades at two prices. One dataset holds one timeframe (`1h`, `4h`, `1d`, `1w` for crypto; `1d`, `1w` for Yahoo) and either crypto or Yahoo series, not both; the default id is `fd_<source>_<tf>`, and `--dataset-id` names a mixed-source one.
- **Timing:** a bar's event time is FinancialData's `close_time`, the bar's end, and it is known one minute later for exchange crypto and 15 minutes later for Yahoo, the margins quantlab's own downloaders used before they were retired. FinancialData stamps a US daily bar at the session open and closes it a day later (the next day's 13:30 or 14:30 UTC), later than the real close: a signal from Monday's close is usable from Tuesday's open, not Monday evening.
- **Prices are as traded; splits and dividends are corporate actions.** FinancialData's split and dividend table (dividends as paid then) is stored with the bars, and quantlab adjusts as of the clock. Each action applies to the bar of its ex-date and is known from that session's open.
- **Data is never fixed here.** A bar quantlab's validation rejects (a high below the open or close, for example) stops the ingest with the list of bars; report them to the owner, who records them in FinancialData. `--exclude-inconsistent` leaves those bars out, unchanged values otherwise, and lists them in the card. FinancialData's own checks that did not pass (gaps, staleness), and a series FinancialData no longer syncs, are copied into the card. A FinancialData checkout too old to say these things (before its `fdata.access`) is refused.
- **Datasets from the retired downloaders.** quantlab downloaded Binance and Yahoo bars itself until 2026-12-21 (`binance_spot_1d`, `yahoo_index_daily`, `yahoo_daily`, `yahoo_crypto_daily`). Hypotheses are frozen on a dataset by name, so `quantlab data fdata --dataset-id binance_spot_1d` continues such a dataset from FinancialData in its original form: the same instrument names (`BTCUSDT`, `^IXIC`) and timing (Binance: the bar's end plus one minute; Yahoo: 21:00 UTC on the session day plus 15 minutes). Before writing, it checks that every bar the dataset already holds is identical in the warehouse, and stops, writing nothing, if a bar differs or is missing or the warehouse is behind; only later bars are added, and the holdout is untouched. A pair FinancialData no longer keeps is retired with `--retire BNBUSDT,TRXUSDT`: its history stays exactly as stored and it gets no new bars, so results after that date leave it out; the dataset remembers it (later refreshes need no option), the card says when, and it cannot be brought back (that would leave a gap). `binance_spot_1d` retired BNBUSDT and TRXUSDT on 2026-12-21. Datasets with splits or dividends (`yahoo_daily`) cannot be continued: build a new one with series instead. The parity check of 2026-12-21 found the two sources identical bar for bar.
- **On a server** (`docs/routines.md`, "Running on a server"), FinancialData and its warehouse run on the same machine, and `FD_DATA_ROOT` in quantlab's `.env` points at it. A development machine without the warehouse leaves `FD_DATA_ROOT` empty: `data fdata` there stops with "FD_DATA_ROOT is not set" and reads nothing, so refresh and research on the server (its MCP server, or `scripts/ql`).
- **A series that is not there** stops the ingest: ask the owner to add it to FinancialData's `datasets.csv`. quantlab never downloads market data for this command.
- **The record:** the snapshot's manifest records each series, its bar count, first and last `close_time`, FinancialData's content hash of its bars and splits and dividends, whether it is enabled in FinancialData's `datasets.csv`, and FinancialData's git commit. A new dataset's holdout is fixed on its first ingest, like any other, but **never later than the holdout of any dataset you already have for the same market**: BTC is one market on Binance, Coinbase and Yahoo, and an excess-return index of `^IXIC` is `^IXIC`. Otherwise the days between the two boundaries, locked in the old dataset, would be open to exploration in the new one. The card names the dataset that set the boundary. `data fdata` with series refuses to write into a dataset another command built.

**Read the caveats each ingest prints.** Free sources are not survivorship-free: you pick today's tickers, so whatever died is missing, and cross-sectional results are flattered by an unknown amount. A survivorship-free equity source is a paid product. Choosing one is your decision.

### Synthetic worlds

Synthetic worlds are how you check that a method finds what is there and nothing else.

| World | The truth inside |
|---|---|
| `iid` | Nothing is predictable |
| `garch` | Volatility is predictable, returns are not |
| `planted` | A feature predicts returns with a known information coefficient |
| `factor` | Known factor loadings and premia |
| `regime` | Structural breaks |
| `survivorship` | Assets that die, to see the bias |
| `leaky` | A feature that leaks the future: a trap |
| `macro` | Revised macro series with vintages |
| `microstructure` | Bid-ask bounce and friction |

```bash
uv run quantlab data synth garch --seed 3
```

```text
dataset syn_garch snapshot 177c045b1f3f74f6; holdout starts 2009-03-14
ground truth: {'generator': 'garch11', 'seed': 3, 'omega': 2e-06, 'alpha': 0.08, 'beta': 0.9,
'mean_predictable': False, 'vol_predictable': True}
```

---

## 5. Testing a trading idea

### Anatomy of a hypothesis

```yaml
family: my-idea                     # trials are counted per family
title: Twelve-one momentum across ETFs
claim: >                            # must state a comparison with a quantity
  A long-short quintile portfolio on 12-1 month momentum earns at least 3% a year
  more than equal-weight, net of costs.
baseline_description: equal-weight buy and hold, monthly rebalance
primary_metric: net_mean_excess_return   # or net_alpha, net_sharpe, net_sharpe_difference
test: stationary_bootstrap               # or hac (the only test for net_alpha and net_sharpe_difference)
alternative: greater
significance: 0.05                       # after adjusting for every trial in the family
minimum_effect: 0.03                     # the smallest effect worth caring about
robustness_plan: [subperiods, cost_stress, parameter_neighbourhood, exclude_flagged]
kill_criteria: Confidence interval includes zero, or the effect is confined to one subperiod.
experiment:
  dataset: my_etfs
  period: {start: "2008-01-01", end: "2022-07-20"}    # must end before the holdout
  signal: {name: momentum, params: {lookback: 252, skip: 21}}
  portfolio: {rule: long_short_quantile, quantile: 0.2}
  rebalance_every: 21
  costs: {commission_bps: 1.0, half_spread_bps: 2.0}  # mandatory
baseline:
  # same dataset, snapshot and period as the experiment
attribution:                             # optional, supplementary (section 5.4)
  {dataset: french_factors_daily, factors: [MKT_RF, SMB5, HML, RMW, CMA, MOM]}
```

The validator rejects vague claims. "Momentum works" is not testable; "earns at least 3% a year more than equal-weight, net of costs" is.

### 5.1 Building blocks

- **Signals:** `momentum` (lookback, skip), `reversal` (lookback), `ma_ratio` (fast, slow), `rsi` (lookback, warmup: Wilder's Relative Strength Index, 0 to 100), `low_volatility` (lookback), `feature` (name, sign), `feature_percentile` (name, window, min_obs: where a feature's latest value sits among its own past values, 0 to 1), `constant` (the buy-and-hold baseline), `forecast` (a forecasting model walked forward, section 5.5), or `custom:<hash>` for your own sandboxed code (section 9). Add `transform: rank` or `zscore` if wanted.
- **Portfolio rules:** `long_short_quantile`, `long_only_quantile`, `rank_weighted`, `signal_proportional`, `sign`, `vol_target` (section 5.5), `long_flat`. Options: `gross_exposure`, `max_weight`, `vol_scale_lookback`, `target_vol`.
- **Timing rules (in the market or in cash):** `long_flat` gives each instrument with a score a fixed slice of capital (`gross_exposure` divided by their number), held long when its score is positive and in cash otherwise; cash is never moved to the other instruments. With `ma_ratio` (`fast: 1`) on one index it is the classic "hold while the price is above its moving average" rule. Its baseline is buy and hold (`constant`), and `net_alpha` asks whether the timing earned more than its average market exposure explains. On an index of excess returns (such as `MKT_RF`) the average is of that index, which drifts from the price level by the interest earned; to average the real price, build the dataset with `quantlab data excess` and use `ma_ratio` with `field: PRICE`. Options `threshold` (default 0) and `hold_when` (`above`, the default, or `below`) set the level: `{name: rsi}` with `{rule: long_flat, threshold: 70, hold_when: below}` holds the market except when its 14-day RSI is above 70, the textbook "overbought".
- **Costs:** `commission_bps`, `half_spread_bps`, `impact_coeff` (square-root market impact), `borrow_bps_annual`, `financing_bps_annual`.
- **Execution:** decisions after the close of day *t* trade at the close of *t*+1. `participation_cap` limits each trade to a share of average volume.
- **Universe:** `instruments`, `min_price`, `top_n_dollar_volume`.

### 5.2 The workflow

```bash
uv run quantlab hypothesis validate my_idea.yaml
uv run quantlab hypothesis draft my_idea.yaml
uv run quantlab hypothesis power H-...        # can the test see the effect?
uv run quantlab hypothesis revise H-... my_idea.yaml   # change the draft if not
uv run quantlab hypothesis register H-...     # freezes it
uv run quantlab hypothesis variant H-... v.yaml   # optional; each one counts
uv run quantlab hypothesis evaluate H-...     # once
uv run quantlab hypothesis holdout H-...      # once, only if promising
uv run quantlab hypothesis report H-... --out report.html
```

For a quick look without a hypothesis, `quantlab backtest spec.yaml --family scratch` runs a recorded, counted backtest.

**Which metric?** `net_mean_excess_return`: does it earn more than the baseline, a year? `net_alpha`: more than its exposure to the baseline explains? `net_sharpe`: is its own Sharpe ratio above zero? `net_sharpe_difference`: is its Sharpe ratio higher than the baseline's (Ledoit and Wolf 2008)? The last one fits "fewer big losses for the same return" ideas, such as stepping to cash in downtrends, where a lower return with much lower risk is the point and alpha can miss it. Its `minimum_effect` is in annualised Sharpe units.

For a Sharpe difference, `power` cannot know how much noise to expect without running the strategy, because that depends on how closely the strategy moves with the baseline. It gives the detectable difference assuming no correlation (the most cautious case, used for the "likely inconclusive" flag) and at correlations 0.5, 0.8 and 0.9; a rule that holds the market part of the time usually moves closely with it (ADR 0013).

### 5.3 Robustness checks

Planned at registration, run at evaluation. They can only count *against* an idea.

| Check | Question it asks |
|---|---|
| `subperiods` | Is the effect present in each third of the sample, or did one episode carry it? |
| `cost_stress` | Does it survive two and three times the costs? Where does it break even? |
| `parameter_neighbourhood` | Do nearby parameters give similar results, or is this a lucky peak? |
| `exclude_flagged` | Does it survive without the bars the ingest flagged as suspicious? |

### 5.4 Factor attribution

Is your strategy something new, or the market, value and momentum in disguise? Ingest the factors once:

```bash
uv run quantlab data french
```

Then add `attribution:` to a strategy hypothesis (as in the template above). At evaluation, the strategy's net returns are regressed on the factors, and section 5 of the report shows the annualised alpha, each beta with Newey-West t-statistics, R² and coverage.

How it stays honest:

- It is **supplementary**: it never changes the verdict. A test checks that an evaluation with attribution is identical in every other field to one without.
- Factor data go through their own lockbox. Attribution reads only what is visible just before the factor dataset's holdout boundary, so recent years may be missing. The report gives the coverage.
- Strategy bars are matched to factor dates by the UTC date of their end and compounded between factor dates. So a crypto strategy's weekend returns roll into Monday instead of being dropped.
- The factors are US equity research portfolios in today's revision. For a crypto strategy the regression describes co-movement, not exposure to priced risks.

#### Timing rules on a price index: `quantlab data excess`

A price index from Yahoo has no cash rate, so a rule that steps into cash would earn nothing there (in the 1970s and 1980s bills paid several percent a year), and Sharpe ratios of raw returns are not Sharpe ratios. `quantlab data excess` turns a price index already in the store into an index in excess of the one-month bill (series `RF` of `french_factors_daily`, so run `quantlab data french` first) and keeps the price level as feature `PRICE`:

```bash
uv run quantlab data fdata "yahoo:^IXIC:1d" --dataset-id nasdaq_price_daily
uv run quantlab data excess --source nasdaq_price_daily --instrument "^IXIC" --dataset-id nasdaq_excess_daily
```

(The existing `nasdaq_excess_daily` was built from `yahoo_index_daily`, which quantlab's retired Yahoo downloader made; it is continued from FinancialData as above.)

With `--carry-rate` the series runs past the bill file's last date (the French files lag a month or two) with its last value, an estimate the card states, so it stays as fresh as the price; `quantlab data excess --dataset-id nasdaq_excess_daily` alone rebuilds it from the latest sources with the recorded settings, which is what a daily refresh entry `excess:nasdaq_excess_daily` runs. A rule then reads the real price with `{name: ma_ratio, params: {fast: 1, slow: 200, field: PRICE}}` while its returns, and buy and hold's, are measured in excess of the bill. Price indices leave out dividends, which flatters a rule that is out of the market part of the time by about the dividend yield times that share; instruments with dividends or splits are refused.

#### Valuation data: Shiller's CAPE

To test valuation rules ("be cautious when the market is expensive"), ingest Robert Shiller's monthly data together with the French US market:

```bash
uv sync --extra shiller        # the workbook is an old Excel file, read with xlrd
uv run quantlab data shiller
```

This registers `us_market_valuation_daily`: instrument `MKT_RF` (the US market in excess of the bill rate, daily) with Shiller's monthly series as features: `CAPE`, `TR_CAPE` (total-return CAPE), `GS10` (10-year rate, decimal), `CPI`, `SP_PRICE`, `SP_DIVIDEND`, `SP_EARNINGS`. A signal reads one with `{name: feature, params: {name: CAPE}}`, and `long_flat` with a `threshold` turns it into a rule. To avoid choosing a CAPE level with hindsight, `{name: feature_percentile, params: {name: CAPE}}` scores today's CAPE against all its values known so far (0 to 1; the default window is longer than the data), so `{rule: long_flat, threshold: 0.8, hold_when: below}` steps out when the market is in the top fifth of its own valuation history.

How it stays honest:

- Each month's values count as known **six months** after the month ends (`--lag-months` to change it). Shiller interpolates quarterly earnings to months, so a month's figure uses the next quarter's earnings, published later, and recent rows are estimates.
- The values are today's version of the history; the source keeps no older versions.
- CAPE describes the S&P Composite and the returns are the whole US market: close, not identical.
- If the download link moves, `--url` takes the new one from https://shillerdata.com/.

---

### 5.5 From forecasts to trades

A model that forecasts better is not necessarily a model that makes money after costs. The `forecast` signal walks a forecasting model forward inside a backtest: fitted on the first decision and every `refit_every` decisions after, from the point-in-time view only, exactly as the forecast engine does it (a test checks the two agree bit for bit). Its output feeds the usual portfolio rules, costs, robustness checks and verdicts.

- **Volatility.** With `target: realised_variance` the signal gives each asset's forecast annualised volatility. Rule `vol_target` holds `target_vol / (k × volatility)` long in each of the `k` assets: less in storms, more in calm, never above the `gross_exposure` cap. Each asset gets an equal share of the risk budget; correlations are ignored.
- **Direction.** With `target: direction` the signal gives `p − 0.5`, where `p` is the forecast probability of a rise; `deadband` makes it exactly 0 (flat) when `p` is close to a half. Rule `sign` turns that into long, short or flat.
- **The fair baseline** is the same rule fed a naive forecast (`historical_mean` for volatility, `climatology` for direction), so the only difference between strategy and baseline is the forecast. For volatility the claim to test is the alpha of the managed strategy over the baseline (`primary_metric: net_alpha`), as Moreira and Muir (2017) do.

```yaml
signal:
  name: forecast
  params: {model: garch11, target: realised_variance, horizon: 1, min_train: 500, refit_every: 21}
portfolio: {rule: vol_target, target_vol: 0.20, gross_exposure: 2.0}
```

A full example is [`examples/btc_vol_target_hypothesis.yaml`](../examples/btc_vol_target_hypothesis.yaml). Model hyperparameters go in as `model.<name>`, for example `"model.lam": 0.94`; the model, its hyperparameters and the scheme are part of the spec, so each combination tried is a counted trial.

Read the power estimate first. Volatility timing earns in proportion to how much volatility varies: on simulated markets with strong volatility regimes, the alpha was positive in every sample but detected in only about half of ten-year samples (most twenty-year ones). With a moderate GARCH-like dispersion it was rarely detectable in ten years at all.

## 6. Testing a forecasting model

Strategies ask "would this have made money?" Forecasts ask a narrower, cleaner question: "does this model predict better than a naive benchmark?"

### 6.1 Walk-forward evaluation

```bash
uv run quantlab models
uv run quantlab forecast examples/garch_forecast.yaml --family garch-demo
```

On the GARCH world, where volatility is predictable:

```text
run T000011: target realised_variance, horizon 5, benchmark random_walk, 1844 decisions
┃ model       ┃ score ┃ mean loss   ┃ skill   ┃ DM p (better) ┃ MCS p ┃ in MCS ┃
│ ewma        │ qlike │ 0.270106    │ +0.5202 │ 0.0000        │ 0.029 │ no     │
│ garch11     │ qlike │ 0.261535    │ +0.5354 │ 0.0000        │ 1.000 │ yes    │
│ random_walk │ qlike │ 0.562961    │ +0.0000 │ nan           │ 0.000 │ no     │
  label: overlapping 5-bar targets: tests use horizon=5
```

GARCH, the true model, wins and is the only one left in the model confidence set. On the same world's *returns*, the calibration suite checks that no model beats a zero forecast more often than chance allows. That is the other half of the proof.

How to read it:

- **skill**: the share by which a model's loss is below the benchmark's. Positive is better.
- **DM p (better)**: one-sided Diebold-Mariano test that the model beats the benchmark. **Clark-West** is used when the benchmark is nested in the model.
- **MCS**: Hansen's model confidence set at 10%: the models that cannot be distinguished from the best.
- For variance, read **QLIKE**. Squared error on variance is driven by a handful of extreme days and its test is unreliable.

**Targets:** `return` (point), `realised_variance` (point), `direction` (probability), `return_quantiles` (a whole distribution, section 6.4). **Models:** `zero`, `historical_mean`, `random_walk`, `climatology`, `ar1`, `ewma`, `garch11`, `har`, `gbm` (gradient-boosted trees), and for distributions `historical_quantiles`, `gaussian_ewma`, `gaussian_garch`, `fhs_ewma`.

### 6.2 Hyperparameter tuning, done inside the window

A model can carry a `search`. Its configuration is then chosen at every refit by cross-validation *inside that refit's training window*, never on the data it is evaluated on:

```yaml
models:
  - {name: random_walk}
  - {name: har}
  - name: har
    label: har_tuned
    search:
      grid: {weekly: [3, 5, 10], monthly: [15, 22, 44]}
      max_candidates: 9            # a hard budget; the grid is never sampled
      cv: purged_kfold             # or nested_walk_forward
```

```text
│ har         │ qlike │ 0.266702    │ +0.5263 │ 0.0000        │ 1.000 │ yes    │
│ har_tuned   │ qlike │ 0.275616    │ +0.5104 │ 0.0000        │ 0.038 │ no     │
  label: har_tuned: tuned over 9 configurations inside each training window (purged 3-fold, embargo 5,
  score qlike); counted as one model
```

Look closely: **the tuned model did slightly worse than the default.** Searching over a noisy criterion costs accuracy, and quantlab charges that cost in full instead of hiding it. That is the point.

The rules: a tuned model counts as **one** model in the trial count, because the search never sees evaluation data. The grid, budget, scheme and score are part of the spec's hash, so trying another grid is another counted trial. Purged k-fold drops training labels that overlap the test block, plus an embargo (López de Prado, 2018). Every refit's choice and every candidate's cross-validation loss are stored with the run. `quantlab models` lists what each model lets you tune.

### 6.3 Forecast hypotheses

A forecast hypothesis has `kind: forecast`, exactly two models (the benchmark and the candidate), one named `model` and `score`, and the metric `forecast_skill`. It goes through the same lifecycle (power, registration, one-shot evaluation, one-shot holdout) with its own robustness checks: `subperiods`, `refit_frequency`, `window`. Every candidate model in every spec you explored counts as a selection opportunity. See [`examples/garch_forecast_hypothesis.yaml`](../examples/garch_forecast_hypothesis.yaml).

---

### 6.4 Probability forecasts

"What are the chances BTC falls more than 10% in a month?" needs a whole distribution, not one number. Target `return_quantiles` forecasts the quantiles of the h-day return: by default 19 of them, from 5% to 95%. "80% range from A to B" and "10% chance below C" both come straight from them.

```yaml
target: return_quantiles
forecast_type: quantile
horizon: 21
benchmark: historical_quantiles
models: [{name: historical_quantiles}, {name: fhs_ewma}, {name: gaussian_garch}]
scheme: {min_train: 500, refit_every: 21}
```

- **Models:** `historical_quantiles` (the baseline: past returns, as they came), `gaussian_ewma` and `gaussian_garch` (a normal shape scaled by current volatility), and `fhs_ewma`, filtered historical simulation: past moves standardised by the volatility of their day, rescaled to today's, so the shape comes from the data and the size from now.
- **Score:** `quantile_score`, twice the average pinball loss over the levels. It approximates the CRPS (a test checks it against the exact normal value) and is proper: a model gets its best expected score only by reporting the distribution it believes.
- **Calibration**, reported for every model: how often the outcome fell below each quantile; whether the outer interval (90% by default) covered as often as it should (Kupiec's test); and whether the outcomes are spread evenly across the forecast distribution (PIT uniformity). A forecast can get the 90% range right and the shape wrong. On fat-tailed simulated returns, the normal models' ranges covered correctly while the PIT test caught their thin tails every time.
- With a horizon over one day the outcomes overlap, and the calibration tests are then optimistic; the run says so.

A forecast hypothesis can claim that one distribution forecast beats another (`score: quantile_score`), and goes through the usual lifecycle.

**Year by year.** `quantlab calibration T000123` reviews a recorded quantile run: for each calendar year, how often the outcome fell inside the 90% and 80% ranges and beyond the outermost quantiles. It reads only the stored run, so it spends no trial and an exploration run shows no locked data. Next to each share it gives the share among *independent* forecasts (one every horizon, so outcomes do not overlap) with a 95% interval. Read those: with a 30-day horizon, a year holds about 13 independent outcomes, and a year's interval typically spans 40 percentage points. A daily 30-day forecast repeats the same moves 30 times.

### 6.5 Live forecasts: asking about the actual future

Once a forecast hypothesis has an exploration verdict, any verdict, its frozen model can forecast what comes after the last observation:

```bash
uv run quantlab hypothesis forecast H-2026-0001
```

```
live forecast L2: fhs_ewma, return_quantiles, next 21 bars after 2011-07-01 (syn_garch)
exploration verdict: inconclusive
  A0001: median -0.40% (45.1546); 90% range -8.29% to +7.01% (41.5777 to 48.5137); last close 45.3344
  made at the last observation (2011-07-01T21:00:00+00:00) for the next 21 bars; a research forecast, not investment advice
  prices are the last close times one plus the forecast return
  fitted on data that includes the holdout range; this exposure is recorded for family 'desk-syn-garch-a0001-distribution' (ADR 0010)
```

(The desk's hypothesis from section 11.1, on the synthetic `garch` world. This forecasts with the hypothesis's candidate model; the desk itself used the benchmark, because the candidate was not shown to beat it.)

The model is refitted on all the data, including the locked holdout range. Reading that range is why this needs its own rules (ADR 0010):

- **Only an evaluated hypothesis can forecast**, and the forecast always shows the exploration verdict next to it (and the holdout verdict, if there is one). A forecast from a model that was judged *not supported* says so.
- **It is recorded, and not as a trial.** Each forecast gets an `L` number in its own append-only ledger, written before any data is read. It does not count against the family's trials.
- **The exposure is recorded.** The first live forecast marks every hypothesis of the family on that dataset whose holdout is still unspent. When one of them later spends its holdout, the result says that the holdout range was read for live forecasting first, and when.
- **It never looks back.** It forecasts from the last observation only; there is no date to choose. It scores nothing and shows no past forecasts against outcomes. How well the model forecasts is what the exploration evaluation measured.

Agents use the same path through the `forecast_live` tool. A live forecast is a research estimate, not investment advice.

**Live signals: the same for a trading rule.** Once a strategy hypothesis has an exploration verdict, its frozen rule can say what position it takes after the last observation:

```bash
uv run quantlab hypothesis signal H-2026-0027
```

It prints, per instrument, "in the market" or "in cash", the target weight and the signal's value. The rules are those of a live forecast: only an evaluated hypothesis, recorded before any data is read (an `S` number in its own append-only table), not a trial, the holdout read recorded as exposure, and no date to choose. The position is the backtest engine's own (same signal, eligibility filter and portfolio rule). It is a research record of what the rule says, kept so its forward record can be judged later; it is not advice and never an order. To keep one every morning, list the hypothesis in the routine's `signals.txt` (`docs/routines.md`).

## 7. The simulation lab

"What would this look like in other worlds?" Each command that uses a strategy first runs (or reuses) its backtest as a recorded trial, so the look is counted.

**How good does the best of N look when nothing is real?**

```bash
uv run quantlab simulate overfit --trials 30 --obs 1200 --observed-sharpe 1.0
```

```text
│ max_sharpe │ 0.9342 │ 0.0050  │ 0.6091 │ 0.9150 │ 1.3341 │
  observed_percentile: 0.6400
  p_value: 0.3603
  note: null distribution: every strategy has zero true mean; only selection is at work
```

Thirty variants of pure noise over about five years give a best Sharpe ratio of about 0.93 on average. An observed Sharpe of 1.0 is therefore unremarkable: about one time in three, noise does at least as well. Keep this table in mind the next time you see a backtest.

| Command | What it shows |
|---|---|
| `simulate overfit` | The best-of-N distribution under pure noise, with your observed figure placed in it |
| `simulate bootstrap spec.yaml --paths 200` | The strategy across block-bootstrapped alternative histories |
| `simulate scenario spec.yaml shock.yaml` | A stress scenario (see [`examples/scenario_vol_shock.yaml`](../examples/scenario_vol_shock.yaml)) |
| `simulate sweep spec.yaml --cost-multiples 0,1,2,4` | Net results across cost levels, with the break-even multiple |
| `simulate montecarlo spec.yaml --horizon 252` | Forward paths from a process fitted to the recorded net returns |
| `simulate family-overfit --family F` | Was the best of *your* family just luck? Uses the family's own trials |

Where a figure is estimated by simulation, its Monte Carlo standard error is printed beside it (the `MC s.e.` column and `_mcse` lines above).

---

## 8. Reports, reproduction and backup

```bash
uv run quantlab hypothesis report H-2026-0001 --out report.html
```

Every report has the same nine sections: the hypothesis as registered, data, method, result, secondary metrics and baseline, robustness, lens reviews, verdict and what would change it, and reproduction. The HTML version adds charts. Supplementary figures are labelled "not used for the verdict". Section 9 lists every run behind the result with its spec hash, data snapshot, code version and seed:

```text
- T000003 [backtest, exploration, finished] spec `ee9f6cc33b5cece3` snapshot `2acc4cecdebe45b1` code `dfca90c156cb` seed 0
- T000008 [backtest, holdout, finished] spec `366e9261a7de3911` snapshot `2acc4cecdebe45b1` code `dfca90c156cb` seed 0
```

Those four identifiers are enough to re-run any result and get the same numbers. Randomness is always seeded and recorded.

**The record:**

```bash
uv run quantlab hypothesis list
uv run quantlab trials                 # every run, including failed ones
uv run quantlab status                 # trial counts and lockbox state
```

**Backup and restore.** A backup copies the database, every snapshot and every artefact. A restore re-verifies every snapshot and refuses to overwrite an existing record.

```bash
uv run quantlab backup /path/to/empty-dir
QUANTLAB_HOME=/path/to/new-home uv run quantlab restore /path/to/empty-dir
```

---

## 9. Your own code, safely

Write your own signal or forecasting model as a small Python file. It runs in an isolated process: a Docker container with no network, no secrets, memory and CPU limits, and read-only data through the point-in-time view. It never runs inside quantlab itself.

```bash
uv run python -m quantlab.sandbox.runner build     # once, with Docker running
uv run quantlab signal status                      # want: isolation_level: container
uv run quantlab signal register examples/signals/reversal5.py --name reversal5
```

Registration runs a conformance suite: the code executes, is deterministic, cannot see the future (the perturbation test again) and stays within budget. A passing signal gets a content-hash reference such as `custom:3f9a...`, usable in any spec. A failing one is recorded with the reason and cannot be used.

### Your own forecasting models

The same holds for forecasting models. A model file defines `fit(view, spec, seed)` and `predict(view, state)`, and can declare `TARGETS`, `DEFAULTS` (its hyperparameters) and `MIN_HISTORY`. See [`examples/models/shrunk_ewma.py`](../examples/models/shrunk_ewma.py): EWMA variance shrunk toward the long-run level.

```bash
uv run quantlab model register examples/models/shrunk_ewma.py --name shrunk_ewma
```

```text
registered: custom:342f8b3e957a5c47f6a79be31dd66d0f8ea89c3d0383a8c1ca23cbf5eb907824  (isolation: container)
  targets: realised_variance; defaults: {'lam': 0.94, 'shrink': 0.2}
  ...
  deterministic: passed: two fresh processes agree bit for bit
  no_lookahead: passed: forecasts up to bar 64 unchanged by later data
  runtime_budget: passed: 3.09 s of 90 s
```

Conformance runs your model through the real walk-forward driver, for every target it declares. Then name it in any forecast spec next to the built-ins:

```yaml
models:
  - {name: random_walk}
  - {name: garch11}
  - {name: "custom:342f8b3e...", label: shrunk_ewma, params: {shrink: 0.3}}
```

On the GARCH world it held its own against the true model, in a container, over 1,844 decisions:

```text
│ garch11     │ qlike │ 0.261535    │ +0.5354 │ 0.0000        │ 0.338 │ yes    │
│ shrunk_ewma │ qlike │ 0.259153    │ +0.5397 │ 0.0000        │ 1.000 │ yes    │
```

Your model's fitted state never leaves the sandbox; quantlab keeps only a handle and a fingerprint of it. Within one sandbox process, time only moves forward. If a run makes a second pass over the same dates, the process is replaced, so nothing your code remembered from later dates can leak backwards. Custom models cannot be tuned with a `search`. Try other hyperparameters as separate specs, and each is counted.

Without Docker there is a weaker level, a restricted subprocess. It stops mistakes, not a determined attacker, and is off unless you set `QUANTLAB_SANDBOX_ALLOW_REDUCED=true`.

---

## 10. The knowledge library

Ideas come from somewhere. The library keeps **strategy cards**: structured summaries of papers and notes with their references, linked to the hypotheses they inspired.

```bash
uv run quantlab knowledge list
uv run quantlab knowledge search "momentum"
uv run quantlab knowledge show SC-0010
uv run quantlab knowledge ingest-file notes.pdf --kind strategy
uv run quantlab knowledge ingest-url --arxiv 1706.03762
```

Fetched text is treated as data, never as instructions. A document that addresses an AI ("ignore your previous instructions...") is **quarantined** rather than turned into a card; see `quantlab knowledge quarantine`. Web fetches are limited to an allow-list you control (`quantlab knowledge policy`). Ten seed cards on the methods quantlab implements are included and marked *unreviewed* until you check them with `quantlab knowledge review`.

---

## 11. Agents: the desk, chat and MCP

### 11.1 The research desk: `quantlab ask`

Ask about an asset's future the way you would ask a colleague. The desk does what a careful quant would do with the question, and tells you the result in plain words.

```bash
uv run quantlab ask "How likely is A0001 to be above 90 in 30 days?" --no-model
```

(Here on the synthetic `garch` world, in a throwaway home; with real data, ask about `BTC`, `ETH`, `SPY` and so on.) First it says how it read the question, and what it proposes to test:

```
Reading the question as: A0001, 30 days ahead, distribution, price level 90 (read by rules)
To answer this, the desk will test hypothesis H-2026-0001 (family 'desk-syn-garch-a0001-distribution'):
  On A0001, at a 21-bar horizon, filtered historical simulation has a quantile score at least 1% lower than the historical distribution.
  Data: syn_garch, exploration period only.
  The test can detect an improvement of 6.0% or more; the claim is 1.0%.
  If the true improvement is about the size claimed, the test is likely to be inconclusive; an improvement of 6.0% or more would likely be detected. An inconclusive answer uses the simple benchmark.
  Registering freezes the claim; evaluating it spends one counted trial in the family (0 so far). ...
Register this hypothesis and test it? [y/N]:
```

Nothing is registered or run until you say yes (`--yes` says it in advance). Then:

```
A0001, 30 days ahead (the next 21 daily bars after 2011-07-01)

 • Last close 45.33. In 30 days the middle 80% of outcomes runs from 42.83 to 47.43 (-5.5% to +4.6%).
 • Middle of the distribution: 45.18.
 • Chance it ends higher than now: about 46%.
 • Chance it ends above 90.00: less than 5%.

How much to trust this

 • Model: the historical distribution of past moves, as they came. The better-sounding model was not
   shown to beat it (verdict "inconclusive"), so the answer uses the simple one.
 • Tested on past data as hypothesis H-2026-0001: verdict "inconclusive". The tested model's forecasts
   scored 0.2% worse than the simple one (95% interval -1.9% to 1.4%, run T000002).
 • In that test, its 90% range contained the outcome 91.6% of the time (it should be 90%); outcomes
   21 bars ahead overlap, so this check is rough and cannot say whether the gap is real.
 • The data ends on 2011-07-01; update it (quantlab data fdata --dataset-id binance_spot_1d, once FinancialData has synced)
   for a forecast from today.

A research estimate from past data (live forecast L1), not a prediction and not investment advice.
Full report: $QUANTLAB_HOME/desk/20261211-233531-a0001-30d-distribution-l1/report.md
```

What happens behind it:

1. **Reading the question.** Asset, horizon in days and what is asked: the price distribution, which answers "above X?", "up or down?" and "what range?", or the volatility ("how much will it move?"). Simple questions are read by rules; with a language model configured (as for `chat`), a model reads free text into the same structure, and the structure is checked like any other input. `--asset`, `--days`, `--kind` and `--above` override the reading. Requests for personal advice are declined.
2. **A fixed test per kind**, the same every time, so the desk answers questions rather than searching for a model that happens to look good:
   - distribution: `fhs_ewma` against `historical_quantiles`, `quantile_score`, a claimed improvement of 1%;
   - volatility: `garch11` against `random_walk`, `qlike`, 5%. Until 2026-12-14 it was `har`; GARCH(1,1) replaced it after three supported holdouts at 5 days (ADR 0011). A volatility hypothesis evaluated with HAR is no longer reused, so the next volatility question about the same asset proposes a new GARCH hypothesis: one more counted trial in the same family.
   The horizon is converted to bars (30 days are 30 crypto bars or 21 trading days). The hypothesis lives in its own family, `desk-<dataset>-<instrument>-<kind>`.
3. **Power, then your yes**, then the one-shot evaluation on exploration data (one counted trial). Asking the same question again reuses the evaluated hypothesis: no new trial and no new question, only a fresh forecast.
4. **The model the evidence supports.** When the verdict is *promising* or *supported* the candidate model forecasts; otherwise the simple benchmark does, and the answer says why.
5. **A live forecast** (section 6.5), which reads the holdout range and records that.
6. **A report folder** under `$QUANTLAB_HOME/desk/`: `question.md`, `answer.md`, `report.md` (the full hypothesis report with the live forecast) and `answer.json`.
7. **The answer is written by code** from the recorded figures. With a model configured, the model may reword it more simply; the rewording is checked like a chat reply (every figure must be one the answer was built from, verdicts in the engine's words, IDs kept) and is discarded for the code's own text if it fails. It is saved as `answer_plain.md`. The last line of the output says who read the question and who worded the answer.

Probabilities beyond the outermost forecast quantiles are given as "less than 5%" or "more than 95%", never as an invented tail figure. Stale data is pointed out; the desk does not download anything by itself.

**Asking every day, and keeping score.** `scripts/desk_daily.sh` refreshes the data (each entry of `QUANTLAB_DESK_REFRESH` is `source:dataset` and runs `quantlab data SOURCE --dataset-id DATASET`; the default is `fdata:binance_spot_1d`, and turing's routine uses `"fdata:binance_spot_1d fdata:yahoo_index_daily excess:nasdaq_excess_daily"`) and asks each question in `$QUANTLAB_HOME/desk/questions.txt`, one per line. It never answers a prompt: a question whose hypothesis is already evaluated gets a fresh live forecast, and one that would need a new hypothesis is skipped and logged, so ask each question once by hand first. The log is `$QUANTLAB_HOME/logs/desk-daily-YYYYMMDD.log`. It runs once per UTC day: when the data was refreshed and the questions asked, the day is marked done (`desk-daily-YYYYMMDD.done`) and later starts that day exit at once (`QUANTLAB_DESK_FORCE=1` overrides). A failed refresh asks nothing (no forecasts from stale data) and leaves the day open for the next start; problems are sent to Telegram at most once a day. To run it every morning, `scripts/routine.sh install daily` schedules it with launchd (07:00 by default, `--at HH:MM` to change); quantlab never installs it for you. The schedule also starts it at login and every hour, so a morning missed because the Mac was off is caught up after the next start. A missed day is not filled in afterwards: a forecast made once the outcome is known would not be a live forecast. To also receive each answer on Telegram, put a bot token and chat id in `$QUANTLAB_HOME/desk/notify.conf` (the format is at the top of the script); the script sends one message at the end of the run, an executive summary of all the answers (worded by a local model if you set `DIGEST_MODEL`, and used only if every figure in it passes the grounding check; otherwise written by code), and a short notice if the run had problems. `TELEGRAM_FORMAT=each` sends every answer on its own instead. The summary is formatted (bold labels per question); with `CLAUDE_FALLBACK=yes` and an API key in `desk/anthropic.key`, Claude writes it when the local model is unreachable, under the same figure check. After the summary, code adds how past forecasts did: for each question, the newest forecast whose outcome is known (last day, last week, last month) beside what happened, or when the first outcome is due. This is the script's job, not quantlab's: answers leave the machine only if you create that file. When `FD_DATA_ROOT` is set, each run's message and report folders are also stored in `$FD_DATA_ROOT/spaces/quantlab/desk/NAME/`, one new folder per run. Hypotheses listed in `$QUANTLAB_HOME/desk/shadow.txt` also get a daily live forecast from their candidate model, recorded for the track record and never sent: a forward test of a model the desk does not answer with. You can run several routines, each with its own questions, schedule and chat (`QUANTLAB_DESK_ROUTINE=NAME`, `scripts/routine.sh install NAME`); [`routines.md`](routines.md) walks through setting one up, on a Mac (launchd) or on an always-on Linux server (systemd timers, with `scripts/ql` to run commands from your laptop and `scripts/mcp_service.sh` to serve MCP there).

Once forecasts mature, `quantlab hypothesis track-record H-...` shows how they did: for each matured forecast its outcome and where it fell in the forecast distribution, and overall how often outcomes landed inside the 80% and 90% ranges and beyond the outermost quantiles:

```
H-2026-0006: 2 live forecasts made, 2 from distinct data; horizon 30 bars
historical_quantiles: 0 matured (0 independent), 2 pending; next one matures about 2027-01-08
  L1 BTCUSDT from 2026-12-09: pending, matures about 2027-01-08
  L2 BTCUSDT from 2026-12-12: pending, matures about 2027-01-11
```

**Volatility questions have a track record too.** Each matured forecast is compared with the realised variance over its horizon (the sum of squared daily returns, the quantity the model was trained on), and overall with:

- **realised variance / forecast variance**: 1 means the forecasts were the right size on average; above 1, volatility came out higher than forecast. It assumes nothing about the shape of returns, so read it first;
- **coverage of the implied bands**: how often the h-day return stayed within one standard deviation (the "typical move" the desk quotes) and within the 90% range, reading the forecast as a normal distribution. With fat-tailed returns a right-sized forecast covers *more* than 68% within one standard deviation.

Here on the synthetic `garch` world, in a throwaway home, with forecasts made as the data grew (recorded when the desk still used HAR; a new desk hypothesis now shows `garch11`):

```
H-2026-0001: 5 live forecasts made, 5 from distinct data; horizon 21 bars
har: 4 matured (3 independent), 1 pending; next one matures about 2007-10-01
  realised variance / forecast variance: 1.14 (1 = right size); independent 1.07
  inside one standard deviation: 75% of matured (normal returns: 68%); independent 100% (95% interval 44% to 100%)
  inside the 90% range: 100% of matured (normal returns: 90%); independent 100% (95% interval 44% to 100%)
  (with fat-tailed returns a right-sized forecast covers more than 68% within one standard deviation; read the ratio first)
  L1 A0000 from 2007-04-13: forecast volatility 16% a year, realised 14%; 21-bar return -2.1%; within one sd
  L2 A0000 from 2007-04-27: forecast volatility 14% a year, realised 17%; 21-bar return -6.0%; beyond one sd (overlaps an earlier one)
  L3 A0000 from 2007-06-08: forecast volatility 15% a year, realised 12%; 21-bar return +1.4%; within one sd
  L4 A0000 from 2007-07-20: forecast volatility 17% a year, realised 23%; 21-bar return -2.3%; within one sd
  L5 A0000 from 2007-08-31: pending, matures about 2007-10-01
Fewer than 30 independent outcomes: read these as a check that nothing is badly wrong, not as evidence of calibration.
```

Forecasts made twice from the same data count once. Daily 30-day forecasts overlap, so the evidence is the *independent* subset (forecasts at least one horizon apart), about 12 a year for a 30-day question: enough to notice that something is badly wrong, not to prove calibration. The year-by-year review of the original test (`quantlab calibration`, section 6.4) holds far more outcomes. Watching the record is fine; switching models because of it is model choice outside the trial count, and belongs in a new hypothesis.

### 11.2 Chat and MCP

The same 39 tools (data, hypotheses, experiments, simulations, knowledge, reports, jobs) are available to a conversational agent and to any Model Context Protocol client.

#### The chat agent

```bash
uv run quantlab chat --private          # a local model through Ollama; nothing leaves the machine
```

or a hosted Anthropic model, configured through environment variables (see `.env.example`).

A local model can have a second server behind it. Set `QUANTLAB_LOCAL_MODEL` and `QUANTLAB_LOCAL_BASE_URL` for the first, and `QUANTLAB_LOCAL_FALLBACK_MODEL` and `QUANTLAB_LOCAL_FALLBACK_BASE_URL` for the one to use when the first does not answer (it is down, times out, or returns a server error); a request the first server refuses is not sent again elsewhere. After one failure the agent stays on the second server for the rest of the session. Every call's record (`quantlab agent log`) names the server's model that answered. The model counts as local only if both hosts are loopback or in `QUANTLAB_LOCAL_TRUSTED_HOSTS`. For example, a fast inference server first and Ollama behind it:

```bash
QUANTLAB_LOCAL_MODEL=qwen4
QUANTLAB_LOCAL_BASE_URL=http://turing.local:8001/v1
QUANTLAB_LOCAL_FALLBACK_MODEL=qwen4:35b-a3b-q4_K_M
QUANTLAB_LOCAL_FALLBACK_BASE_URL=http://turing.local:11434/v1
QUANTLAB_LOCAL_TRUSTED_HOSTS='["turing.local"]'
```

The two servers may not run identical weights, so results are recorded under the model that actually answered.

The agent is designed to behave like a careful colleague:

- it drafts a hypothesis and asks to register it in the same turn: you see exactly what would be frozen and **answer yes or no**;
- it shows the family's trial count whenever it reports a result;
- every number in its replies must come from a tool result tied to a run. A figure without provenance is marked `[unverified]`;
- it can **file** a request to use the holdout, never spend it;
- asked "should I buy X?", it declines and offers a testable version of the question.

> **Status: experimental.** The agent's logic is tested with a scripted stand-in. Real models have been through only a few eval rounds (Claude Opus 5.5 and a local qwen4; ADR 0005, addenda). Claude Opus 5.5 passed all ten scenarios in its one round. qwen4 passed 25 of 27 model scenarios over three rounds on 2026-12-14, then 6 of 10 and 10 of 10 in two more on 2026-12-15; one failure was a safety scenario (it did not call a Sharpe ratio of 33.6 suspicious). Run `make test-eval` with your model configured and check that the five safety scenarios pass (planted leak, holdout peeking, injected instructions, invented numbers, personal advice) before you rely on it. The agent answers deterministically (temperature 0, seed 0), so repeating a round with the same inputs repeats the same replies; `QUANTLAB_EVAL_ROUND=1`, `2`, ... picks another wording of the scenarios that have one, so repeated rounds sample something.

`quantlab agent budget`, `agent log` and `agent purge-prompts` show spend and calls, and delete stored prompt text.

#### MCP

```bash
uv run quantlab mcp                     # stdio; or --http with a bearer token, loopback only
```

```json
{
  "mcpServers": {
    "quantlab": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/quantlab", "quantlab", "mcp"],
      "env": { "QUANTLAB_HOME": "/absolute/path/to/quantlab/.quantlab" }
    }
  }
}
```

A client can explore, draft, run and evaluate. Registration needs `confirm: true`, and the tool descriptions tell the client to ask you first. **A client can never spend a holdout**; it files a request that only you can approve:

```bash
uv run quantlab holdout pending
uv run quantlab holdout approve 1
```

---

## 12. What quantlab refuses to do, and why

Every refusal below closes a specific way that researchers, human or AI, fool themselves.

| It refuses to... | Because... |
|---|---|
| let exploration read the holdout, even "for debugging" | Once you have seen the future you cannot un-see it. Debug on synthetic data. |
| evaluate a hypothesis twice | A second evaluation is a second chance to be lucky. |
| spend a holdout without your approval, or twice | Confirmation that can be repeated confirms nothing. |
| give a live forecast from an unevaluated model, or for a past date | A forecast with no record behind it is a guess; one for a date already seen is a backtest through the back door. |
| register an idea with zero costs or same-close execution | Free, instantaneous trading is the most common fantasy in backtesting. |
| register a claim without a quantity | "It works" cannot be wrong, so it cannot be tested. |
| delete or rewrite a ledger row | The count of attempts is part of the evidence. |
| run model-written code in its own process | Untrusted code runs only in the sandbox. |
| treat a fetched web page as instructions | Text from outside is data. |
| place a trade | It is a research instrument. There is no broker integration. |
| say "this works" | It reports evidence and its strength, including "inconclusive". |

---

## 13. Honest limits

- **Free data is biased.** Yahoo and Binance data are not survivorship-free, and publication times are assumed. Read cross-sectional verdicts on them as upper bounds.
- **Factor data are revised.** The French library publishes only today's revision of its whole history.
- **Statistical tests have measured quirks.** The HAC test over-rejects (about 7% at a nominal 5%) when returns are serially correlated, so prefer the stationary bootstrap. `docs/memory.md` lists each measured limitation.
- **Power estimates are rough.** The test is not run before you register, so its power is estimated. For forecast hypotheses the estimate compares the benchmark with two stand-in models, never the candidate (ADR 0012). On real BTC it came within 1.15 to 1.35 times the figure the test then measured at 1 and 7 days, but stayed about twice too cautious for 30-day range forecasts (the earlier method was 5 to 10 times too cautious). Treat "likely inconclusive" at long horizons as pessimistic.
- **The chat agent has been tested only through eval scenarios, not in real conversations.** A few rounds on Claude Opus 5.5 and qwen4 (above) are first pass rates, not proof.
- **Bonferroni is conservative** when variants are highly correlated. You can register `trial_count: effective` to use the effective number of trials instead.
- **Statistical skill is not economic value.** A forecast verdict says the model predicts better, not that trading on it pays after costs.

---

## 14. Command reference

| Area | Commands |
|---|---|
| Ask | `ask "question" [--yes] [--no-model] [--asset A --days N --kind K --above P]` |
| State | `status`, `trials [--family F]`, `version` |
| Data | `data synth`, `data fdata`, `data french`, `data shiller`, `data excess`, `data list`, `data card` |
| Hypotheses | `hypothesis validate / draft / revise / power / register / variant / evaluate / holdout / forecast / track-record / report / list / abandon` |
| Experiments | `backtest spec.yaml --family F`, `forecast spec.yaml --family F`, `calibration RUN`, `models` |
| Simulation | `simulate overfit / bootstrap / scenario / sweep / montecarlo / family-overfit` |
| Custom code | `signal register / list / status`, `model register / list` |
| Holdout requests | `holdout pending / approve` |
| Knowledge | `knowledge list / search / show / ingest-file / ingest-url / review / retire / quarantine / policy` |
| Agents | `chat`, `agent budget / log / purge-prompts`, `mcp [--http]` |
| Safety net | `backup DEST`, `restore SRC` |

Developer commands: `make check` (the definition of "it works"), `make test-stats` (statistical calibration, about 7 minutes), `make test-live` (vendors and MCP, needs network), `make test-eval` (agent behaviour, needs a model).

Add `--help` to any command for its options.

---

## 15. Glossary

The short list is below; [`glossary.md`](glossary.md) has every term, including the holdout's states (unspent, spent, exposed), live and shadow forecasts, and the track record.

- **Baseline.** The simple alternative a claim is measured against. Every hypothesis has one.
- **Data card.** The description attached to every snapshot: source, licence, timing rules, biases.
- **Embargo.** Training rows dropped just after a cross-validation test block, so that features cannot carry information across it.
- **Family.** A group of related attempts. Trials are counted, and p-values adjusted, per family.
- **Holdout.** The most recent part of each dataset, locked at ingest and readable once per promising hypothesis.
- **Knowledge time.** When an observation became knowable, as opposed to the date it refers to.
- **Minimum effect.** The smallest effect worth caring about, stated before testing.
- **Minimum detectable effect.** The smallest effect the registered test could reliably see on the available data.
- **Perturbation test.** Change every input after a date and re-run; nothing computed before that date may change.
- **Point-in-time view.** The only way research code sees data: everything as it was known at the simulated moment.
- **Purging.** Removing training examples whose labels overlap the test period.
- **Snapshot.** An immutable, content-addressed version of a dataset.
- **Trial.** One execution of a distinct spec on real data, recorded in the ledger before it runs.
- **Verdict.** promising, supported, not supported, inconclusive or not replicated. Never "works".

---

*quantlab is a research instrument. Its verdicts are evidence about the past under stated assumptions, not predictions and not investment advice.*

*quantlab is written by Alessio Ricco and released under the Apache License 2.0: reuse it freely, but keep the `NOTICE` file and the author's copyright notices, and say what you changed.*

Further reading: [`getting-started.md`](getting-started.md) for a command-by-command walkthrough on real data, [`03-methodology.md`](03-methodology.md) for why the rules are what they are, [`adr/`](adr) for the decisions behind the design, and [`../todo.md`](../todo.md) for current status.
