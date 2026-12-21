# 0015 Market data comes from FinancialData

Date: 2026-12-21
Status: accepted (the owner asked for it on 2026-12-21); the retirement of the Binance and Yahoo downloaders waits for the owner's approval of the parity report

## Context

The owner keeps a market-data warehouse, FinancialData (`../FinancialData`, local, no remote), that downloads, stores and checks bars from binance, bybit, coinbase, kraken and yahoo (1h, 1d, a few 1w; more timeframes per source). Its rules for every other project (`../FinancialData/docs/DATA_ACCESS.md`, read 2026-12-21): never download market data yourself; the warehouse (`$FD_DATA_ROOT`) is read-only; read through `fdata.bars.read_bars`; read a series' `descriptor.md` first; report data problems to the owner instead of fixing them; never redistribute.

FinancialData's bars contract (its `docs/AGENTS.md` section 4, read 2026-12-21): `open_time`, `close_time` (UTC; the bar's end, exclusive), OHLC as traded and never adjusted, `volume`, `captured_at`, `revision`; closed bars only; no gaps filled. Daily exchange bars are stamped at the session open, so a US session's `close_time` is the next day's open time (13:30 or 14:30 UTC). Since its commit 9f51d2f (2026-12-21) it has a split and dividend table, `fdata.events.read_events`: `kind`, `ex_time` (the ex-date session's open; known from then on), `ratio` (n new shares for d old), `amount` (dividend per share as paid then).

quantlab downloads its own bars today (`data binance`, `data yahoo`); two copies of the same markets would drift apart, and quantlab's docs already say vendors are adapters.

## Decision

- **A new adapter, `quantlab.data.adapters.fdata`**, and `quantlab data fdata SOURCE:SYMBOL:TF ...`, which read the warehouse through `fdata` and write ordinary quantlab snapshots through `DataStore.write_snapshot` (content-hashed, holdout fixed on the first ingest by quantlab's rule, `lockbox.json` never touched afterwards).
- **Mapping:** `instrument_id` = `<source>:<symbol>` (the same market on two exchanges is two instruments); `event_time` = `close_time`; `knowledge_time` = `close_time` + one minute for exchange crypto and + 15 minutes for Yahoo, the margins of the current Binance and Yahoo adapters.
- **Datasets:** one timeframe, and either crypto or Yahoo series, per dataset (calendars, periods per year and margins differ); default id `fd_<source>_<tf>`. An fdata ingest refuses a dataset another adapter built: existing datasets, their snapshots, the trials that cite them and their holdouts stay as they are, and fdata datasets get new ids with their own holdout.
- **Holdouts follow the market:** a new fdata dataset's holdout starts no later than the earliest boundary of any existing real dataset carrying the same market (`quantlab.data.markets`): a crypto pair is its base asset (both assets for a crypto-quoted pair), anything else its symbol, so `nasdaq_excess_daily` counts as `^IXIC`. Otherwise the days between the two boundaries would be locked in one dataset and open in the other. The cap only makes a boundary earlier, applies on the first snapshot only, and is recorded in `lockbox.json`, the manifest and the card. With turing's datasets on 2026-12-21 this puts `^IXIC` at 2021-10-30 (from `nasdaq_excess_daily`; the rule alone gives 2021-12-19) and BTC at 2024-07-01 (from `yahoo_crypto_daily`; the rule alone gives 2025-02-05).
- **Provenance:** the manifest's `source_params` records each series, its bar count, first and last `close_time`, revised-bar count and `descriptor.md` hash, and FinancialData's git commit and whether its tree was dirty.
- **No fixing:** values are never changed. A bar quantlab's validation would reject stops the ingest with the list (to report to the owner); `--exclude-inconsistent` leaves such bars out and lists them in the card. FinancialData's checks that are not `ok` are copied into the card.
- **Splits and dividends** become quantlab `corporate_actions`, so prices stay as traded and are adjusted as of the clock. `ex_date` is the `close_time` of the first bar that opens at or after `ex_time` (the previous bar closes at `ex_time`, so passing it through would apply the action one bar early); `knowledge_time` = `ex_time`. (A first draft refused Yahoo stocks behind `--allow-unadjusted` while FinancialData had no such table; it was dropped the same day.)
- **Dependency:** FinancialData is an optional extra `fdata`, an editable path source (`../FinancialData`). Only `quantlab.data.adapters.fdata` may import it (import-linter), lazily, so quantlab and CI run without it; `make setup` adds the extra when the checkout exists. Its tests use synthetic warehouse folders: a fake warehouse everywhere, and the real `fdata` reader where it is installed.
- **Retirement:** `data binance` and `data yahoo` stayed until the owner approved the parity report (2026-12-21, below) and were then removed, with the `yahoo` extra. French and Shiller are not market bars and stay quantlab adapters.
- **Continuation (option A, owner 2026-12-21):** hypotheses are frozen on a dataset by name and their live forecasts read its latest snapshot, so the retired downloaders' datasets are continued from the warehouse in their original form (`fdata.continue_dataset`): the same instrument names and timing rules, stored rows kept exactly, only later bars added, holdout untouched. Each continuation repeats the parity check on the history the dataset holds and writes nothing if a bar differs or is missing or the warehouse is behind. Instruments FinancialData stops keeping are retired explicitly (history kept, no new bars, recorded and remembered, one way): on 2026-12-21 the owner disabled BNBUSDT and TRXUSDT there and retired them from `binance_spot_1d`; no live hypothesis uses them (only H-2026-0001, cross-sectional, evaluated). Datasets with corporate actions are not continued. This bends the first decision's "fdata datasets get new ids" to keep its intent: the record and its forward tests carry on unchanged.

## Alternatives considered

- **Read FinancialData's Parquet files directly** with polars: no dependency, but against its rule 4 (the layout may change; the API says so).
- **Keep `event_time` at quantlab's Yahoo stamp (session date 21:00 UTC)**: closer to the real close and to the old snapshots, but it would infer a time FinancialData does not state; the brief and FinancialData's contract both use `close_time`, which is later, so never a look-ahead.
- **Map instruments to bare symbols (`BTCUSDT`)**: keeps the desk's asset names working unchanged, but merges two venues' prices if a dataset ever mixes them.
- **A hard dependency**: would break CI and any machine without the checkout (FinancialData has no remote).

## Consequences

- One copy of each market, checked in one place; data findings are recorded where the data lives.
- **Yahoo daily bars become known 16.5 to 17.5 hours later than with `data yahoo`** (the next session's open plus 15 minutes, 13:45 or 14:45 UTC with daylight saving, instead of 21:15 UTC on the day; the parity report of 2026-12-21 measured 17.5 hours on a winter bar). When the next day is not a session (a Friday bar), the stamp is still one day after the open. Results on fdata Yahoo datasets are not comparable bar-for-bar with results on `yahoo_index_daily`; strategies that trade at the close of the signal day effectively trade a session later.
- Instruments are named `source:symbol`; the desk's asset resolution (`BTC` from `BTCUSDT`) must learn to strip the source before the daily routine switches to fdata datasets.
- quantlab's operative copy on turing needs the warehouse and an `fdata` checkout there, or snapshots built on the Mac and copied; the owner chooses.
- Revisit when FinancialData offers `fdata.access.bars(as_of=...)` or records when an event was announced (today an action is known only from its ex-date).

## Parity, 2026-12-21

turing's `binance_spot_1d` (snapshot 83e8cdc67223db9b, 20 pairs) and `yahoo_index_daily` (1dbe1070cc5efaa6, ^IXIC) against fdata-based snapshots built from the warehouse at FinancialData commit 1fcdfeb: 74,173 common bars, every open, high, low, close and volume within 1e-6 relative (all differences 0), no bar on one side only within the common range. The only difference: nine pairs had one more bar (2026-12-21) in quantlab's snapshot, refreshed that morning after those warehouse series were last synced. BCHUSDT starts 2019-11-28 in both. The four Binance outage bars of 2018-02-08 are identical. Report: `my-research/2026-12-21-financialdata-parity.md` (not in git). Retiring `data binance` and `data yahoo` waits for the owner's approval of it.
