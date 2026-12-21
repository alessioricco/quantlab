# 04 Data

## Principles

1. **Every observation has two times:** the period it describes (`event_time`) and the moment it became knowable (`knowledge_time`). Research code can see an observation only once the simulated clock has passed its `knowledge_time`.
2. **Revisions are new rows, not overwrites.** A revised figure has the same `event_time` and a later `knowledge_time`. Asking "what was the value as of date D" returns the latest row known by D.
3. **Datasets are versioned snapshots.** Runs record the snapshot they used.
4. **Datasets describe their own limits.** Each has a data card stating coverage, known biases, licence terms, and how `knowledge_time` was determined.
5. **Vendors are adapters.** The core depends on the dataset schema, never on a vendor's API.

## Dataset kinds and schemas

| Kind | Key columns | Notes |
|---|---|---|
| `bars` | instrument_id, event_time (bar end), open, high, low, close, volume, knowledge_time | Raw, unadjusted prices. Daily to start; intraday bars later. |
| `corporate_actions` | instrument_id, ex_date, kind (split, dividend, spin-off, delisting), ratio or amount, knowledge_time | Adjustment is computed on the fly as of the clock, never baked in. |
| `reference` | instrument_id, symbol history, exchange, asset class, currency, listing and delisting dates, sector history | Symbols change; `instrument_id` is permanent. |
| `universe_membership` | universe_id, instrument_id, start, end, knowledge_time | Point-in-time index or screen membership. |
| `fundamentals` | instrument_id, fiscal_period_end, item, value, knowledge_time (filing or publication time) | The gap between period end and publication is where look-ahead usually hides. |
| `macro` | series_id, event_time (reference period), value, knowledge_time (release time), vintage | Use vintage data where the source provides it. |
| `factor_returns` | factor_id, event_time, value, knowledge_time | Published research factors for baselines and attribution. As built, factor returns are stored in the `macro` table (`series_id` is the factor) of their own dataset; see `data/adapters/french.py`. |
| `calendar` | exchange, session date, open, close, early-close flag | Drives bar alignment and execution timing. |

Instruments in scope for the first version: equities and exchange-traded funds, index and commodity futures (as continuous series with documented roll rules, plus the individual contracts where available), spot foreign exchange, and major crypto pairs. Which of these the user cares about is an open question; build the schema for all and adapters only for what is asked.

### Price adjustment

Backward-adjusting a whole history using all future splits and dividends is itself a form of look-ahead in levels and can distort signals that use price thresholds. The point-in-time API therefore returns, for a clock time T, prices adjusted using only corporate actions with `ex_date <= T`, and returns series are computed from adjusted prices consistently. Raw prices are always available for filters such as "price above 5".

### Knowledge time when the source does not give it

Many free sources give no publication time. The adapter must then apply a documented conservative rule and record it in the data card: for daily bars, the exchange close plus a margin; for fundamentals, the filing date where available, otherwise period end plus a fixed lag (for example 90 days for annual, 45 for quarterly, configurable); for macro series without vintages, the scheduled release lag. A dataset built on assumed lags is flagged `knowledge_time: assumed`, and reports mention it.

## The point-in-time API

The only way research code reads data.

```python
class Clock: now: datetime            # simulated time, UTC

class PIT:
    def bars(self, instruments, fields, lookback, *, adjust=True) -> Frame
    def latest(self, dataset, keys, items) -> Frame          # last known values as of clock
    def universe(self, universe_id) -> list[InstrumentId]    # members as of clock
    def calendar(self, exchange) -> Calendar
    def history_window(self, ...) -> Frame                   # everything known as of clock within a window
```

Rules enforced inside the implementation:

- Every query adds `knowledge_time <= clock.now`.
- Every query intersects with the caller's **access scope**: exploration scope excludes the holdout range; holdout scope requires a valid token (see `03-methodology.md`). An out-of-scope request raises `LockboxViolation`, which is logged.
- The handle is bound to a clock at construction. Engines advance the clock; signal and model code cannot.
- Returned frames are copies or read-only views. They carry metadata (dataset, snapshot, as-of time) that the run record collects.
- For speed, engines may request a pre-materialised panel for a whole backtest. The panel is built by the data layer with the same filters and the engine then exposes it to signal code through per-date views that hide rows beyond the current date. A **perturbation test** (see testing) verifies that changing any data after time T never changes any output at or before T.

## Storage

- Parquet, partitioned by dataset and by year (and by instrument bucket for large bar sets). DuckDB queries them in place.
- A snapshot is a manifest: dataset ID, schema version, list of files with SHA-256, row counts, min and max times, creation time, adapter version, source parameters. Snapshot ID is the hash of the manifest.
- Ingestion writes to a staging directory, validates, then atomically registers a new snapshot. Old snapshots are kept until explicitly pruned, and pruning refuses snapshots referenced by runs unless forced.

## Validation on ingest

Per dataset kind, with results stored in the data card and failures blocking registration unless the user overrides:

- Schema and types; no duplicate keys; times timezone-aware and monotonic per key.
- Bars: high at least max(open, close) and low at most min(open, close); non-negative volume; no bars on non-session days; gaps against the calendar listed; returns beyond a robust threshold flagged as suspect (not removed); long runs of unchanged closes flagged as stale.
- Corporate actions reconcile with price jumps on ex-dates within tolerance.
- `knowledge_time >= event_time` everywhere.
- Universe membership intervals do not overlap for the same instrument.
- Cross-source checks where two sources cover the same series.

Flags are data: experiments can include or exclude flagged observations, and the robustness plan runs both.

## Sources

Choose adapters with the user (see open questions). Guidance:

- **Start with sources that are free, stable, and clearly licensed for research use**, to get the pipeline working end to end: a central-bank or statistical-agency macro database with an API and vintage support; a widely used academic library of factor and portfolio returns; exchange-published historical data where the exchange offers it.
- **Equity price history that is survivorship-free and has point-in-time fundamentals is generally a paid product.** Free equity price sources typically omit delisted companies and have unclear terms of use. If the user starts with a free source, the data card must state the survivorship bias, and verdicts on equity cross-sectional hypotheses carry that caveat prominently.
- **Before writing any adapter, read the source's current terms of use and API documentation.** Record the licence and any redistribution or automated-access restrictions in the data card. Do not scrape sites whose terms forbid it. Respect rate limits; cache raw responses.
- **Vendor keys** come from the environment. Raw vendor responses are cached under the data directory and are not committed or redistributed.

### FinancialData (ADR 0015)

Market bars come from FinancialData, the owner's warehouse (`$FD_DATA_ROOT`, read-only; rules in `../FinancialData/docs/DATA_ACCESS.md`). Never download market data in quantlab; a missing series is requested from the owner, who adds it to FinancialData's `datasets.csv`. `quantlab.data.adapters.fdata` (the only module that may import `fdata`) reads a series with `fdata.bars.read_bars` and maps it into the `bars` schema:

| quantlab | from FinancialData |
|---|---|
| `instrument_id` | `<source>:<symbol>`, e.g. `binance:BTCUSDT`, `yahoo:^GSPC` |
| `event_time` | `close_time` (the bar's end; for daily exchange bars, one day after the session open) |
| `knowledge_time` | `close_time` + 1 minute (binance, bybit, coinbase, kraken) or + 15 minutes (yahoo); assumed |
| OHLCV | as traded, unchanged; bars quantlab's validation rejects stop the ingest unless excluded and listed |

The manifest records each series, its bar count, first and last `close_time`, FinancialData's content hash of the series (`fdata.access.series_info`) and whether it is enabled in its `datasets.csv`, and FinancialData's version and git commit (`fdata.access.capabilities`, which must offer bars, events, series_info, status and content_hash, or the checkout is refused); FinancialData's checks that are not `ok`, and a series it no longer syncs, go into the card. Splits and dividends (`fdata.events.read_events`) become `corporate_actions`: `value` is a split's ratio (new shares per old) or a dividend's amount as paid then; `ex_date` is the `close_time` of the first bar that opens at or after FinancialData's `ex_time` (the ex-date session's open, which is also the previous bar's `close_time`, so passing it through would land the action one bar early); `knowledge_time` is `ex_time`. **Holdouts follow the market, not the dataset.** A new fdata dataset's holdout starts no later than the earliest boundary of any real dataset carrying the same market (`quantlab.data.markets`: a crypto pair is its base asset, both assets for a crypto-quoted pair such as ETHBTC; anything else its symbol, so a derived `excess` dataset of `^IXIC` counts as `^IXIC`). `DataStore.write_snapshot(..., holdout_not_after=(boundary, reason))` applies it on the first snapshot only, never later than the rule's own boundary, and records `capped_by` in `lockbox.json`. Close substitutes that are different instruments (the S&P 500 and the French market factor) do not match. quantlab's own Binance and Yahoo downloaders were removed on 2026-12-21 after the parity report found their bars identical to FinancialData's. **Their datasets are continued, not replaced** (`fdata.continue_dataset`, `quantlab data fdata --dataset-id DATASET`): hypotheses are frozen on a dataset by name, so `binance_spot_1d` and `yahoo_index_daily` get new snapshots from the warehouse in their original form (instrument names; Binance: bar end + 1 minute; Yahoo: session date 21:00 UTC + 15 minutes). Each continuation keeps the stored rows exactly, adds only later bars, and writes nothing if any held bar differs or is missing in the warehouse, or the warehouse is behind; the holdout is untouched. Instruments the warehouse no longer keeps are retired (`retire=`, `--retire`): kept exactly, no new bars, recorded with the date in the dataset's `retired.json` (beside `lockbox.json`, since a retirement with no new bars writes no snapshot) and in each later snapshot's `source_params["retired"]`, and remembered; one way, since bringing one back would leave a gap. Datasets with corporate actions are not continued (the retired Yahoo rule dated actions a day before the ex-date; FinancialData dates them from it).

## Synthetic generators

In `data/synthetic/`, each producing datasets in the standard schemas with a seed and a ground-truth record:

| Generator | Purpose |
|---|---|
| Independent Gaussian and fat-tailed returns | The null. Nothing to find. |
| GARCH-type volatility clustering, no mean predictability | Volatility is forecastable, returns are not. |
| Factor model with known loadings and premia | Cross-sectional tests with known truth. |
| Planted signal of chosen strength and decay | Power tests; "can we detect an effect of size X". |
| Regime-switching drift and volatility | Non-stationarity; structural-break handling. |
| Survivorship world | Assets that die after poor returns, delivered both with and without the dead, to demonstrate and test the bias. |
| Leaky dataset | A column that encodes future returns with a `knowledge_time` set correctly late; reading it early must be impossible. |
| Revised macro series | First prints and later revisions, to test vintage handling. |
| Microstructure-lite bars | Bid-ask bounce and stale prices, to test cost models and spurious reversal. |

These are used by tests, by the methodology's "synthetic first" rule, and by the user through the simulation tools.

## Data cards

One per dataset, stored in the metadata database and rendered as Markdown: description, source and licence, coverage (instruments, dates, frequency), how each time column is defined, survivorship status, adjustment conventions, validation summary, known issues, snapshot history. The agent reads data cards and must mention material limitations when reporting results that depend on them.
