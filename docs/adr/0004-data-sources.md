# 0004 First real data sources: Binance public klines and Yahoo Finance

Date: 2026-12-09
Status: accepted

## Context

Open questions 1 to 4 asked which markets and sources matter. The user's instruction for this session: use the web, Yahoo Finance libraries, or free Binance API access. Both endpoints were probed on 2026-12-09.

## Decision

- **Binance** spot klines from `https://data-api.binance.vision/api/v3/klines` (public market data, no key). Bars are keyed on their scheduled end (`openTime` + interval): during the 8 February 2018 outage Binance reported four daily bars that closed at 00:28, which would otherwise fall off the session grid. Truncated bars are kept and counted in the data card. The still-open current bar is dropped.
- **Yahoo Finance** daily bars through `yfinance` (optional extra). Yahoo serves prices already split-adjusted over the whole history; the adapter undoes that and stores splits and dividends as corporate actions so adjustment happens as of the clock.
- Both data cards state: **not survivorship-free** (the instrument list is chosen today), **knowledge times assumed** (close plus a margin), single source with no cross-check, and the vendor's terms (cached locally, not redistributed, not committed).
- Holdout boundaries set by policy at ingest: Binance from 2025-01-28, Yahoo from 2022-07-21.

## Alternatives considered

- A macro database or academic factor library first (the design doc's suggestion): better licensed and survivorship-clean, but not what the user asked for; still worth adding for baselines and attribution.
- Yahoo's adjusted close as-is: simpler, and exactly the look-ahead in price levels the data doc warns about.

## Consequences

- Cross-sectional results on either dataset carry a survivorship caveat that reports print. Verdicts on equity cross-sections from Yahoo data should be read as upper bounds.
- Crypto pairs that were delisted are absent; a universe of "today's large pairs" flatters momentum-type strategies.
- No paid vendor was chosen; that remains the user's decision.

## Addendum, 2026-12-10: academic factor library

The Kenneth R. French Data Library is added for factor attribution (`data/adapters/french.py`, `quantlab data french`): US research factors MKT_RF, SMB, HML, RMW, CMA, MOM, RF and SMB5 (the five-factor file's SMB), daily or monthly, stored as a `macro` table in decimal returns. Format and URLs were checked against the live site on 2026-12-09 and re-checked by the live contract test on 2026-12-10.

- **Knowledge time is assumed**: the source publishes no release times. An observation of month M is knowable from the first day of month M+3. This is conservative against the one observation available (October data not yet posted on 9 December).
- **No vintages**: the library republishes the whole history after CRSP revisions and method changes. Values are today's vintage. The data card says so, and the attribution says a regression on them describes exposure to the factors as defined now.
- **Terms**: the site and files carry a copyright notice and state no licence, terms of use or rule on automated access. The data are downloaded for personal research, cached under the research home and not committed or redistributed.
- **Lockbox**: a factor dataset gets a holdout boundary like any other, and attribution reads only before it. The cost is that attribution of recent exploration periods may be cut short, and holdout evaluations carry no attribution.

## Addendum, 2026-12-14: Shiller's valuation data (CAPE)

Robert Shiller's monthly US stock market data (`data/adapters/shiller.py`, `quantlab data shiller`) are added so valuation timing (CAPE) can be tested. The user asked for this on 2026-12-14. The page and the file layout were checked on 2026-12-14 (https://shillerdata.com/, `ie_data.xls`; the Yale page refused connections that day).

- **One dataset, two sources.** Shiller's file has no short-term rate, so a timing rule's cash could not earn the bill rate. The dataset `us_market_valuation_daily` therefore takes its returns from the French US market in excess of the bill (`MKT_RF`, daily, as `french_factor_prices_daily`). Shiller's series are attached to it as monthly `features`: CAPE, total-return CAPE, the 10-year rate, CPI, and S&P price, dividends and earnings. CAPE describes the S&P Composite, which is close to the CRSP market but not the same; the card says so.
- **Knowledge time is assumed: six months after the month ends.** The source interpolates quarterly earnings to months linearly, so a month's figure uses the next quarter's total, which is published weeks to months later. Recent rows are estimates. A ten-year earnings average barely moves in six months, so the cautious delay costs little. Months not complete when the file is read are dropped.
- **No vintages**: the values are the download's vintage.
- **Terms**: the page states no licence, only a disclaimer (use at one's own risk, not investment advice). The data are kept locally and not redistributed or committed.
- **Reading the file**: an old binary Excel workbook, read with `xlrd` (the optional `shiller` extra), data only, size-capped, its signature checked before parsing.

## Addendum, 2026-12-14: derived excess-return indices

`quantlab data excess` (`data/adapters/excess.py`) builds a dataset from two already in the store: a price index (for example ^IXIC from Yahoo, from 1971) in excess of the one-month bill (`RF` of `french_factors_daily`), with the price level kept as feature `PRICE`. Cash in a timing rule then earns the bill rate, and the rule can read the real price (`ma_ratio` with `field`). The bill rate of a day is treated as known at that day's close (it is set in advance), as for `french_factor_prices_daily`. v1 refuses instruments with corporate actions; price indices omit dividends, which the card states.

This also exposed a detail of H-2026-0022: its 200-day average was computed on the French `MKT_RF` excess-return index, not on a price level. The two drift apart by the interest and dividends earned, by a few percent over 200 days in high-rate years, so that test measured a close variant of the textbook rule. Its verdict stands as registered.

## Addendum, 2026-12-21: superseded for market bars by ADR 0015

Market bars now come from FinancialData, the owner's warehouse; the Binance and Yahoo downloaders described above were removed after a parity check found their bars identical to FinancialData's. Their datasets keep every snapshot and holdout and are continued from FinancialData in their original form (ADR 0015). The French and Shiller adapters are unchanged.
