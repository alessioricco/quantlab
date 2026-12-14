# 0010 Live forecasts: when a model may read the locked holdout to forecast the future

Date: 2026-12-10
Status: accepted (decided by the user); implemented 2026-12-11

## Context

The user wants a research desk: plain questions such as "how likely is BTC to be above $X in 30 days?" answered with honest probabilities (`quantlab ask`, docs/06-agent.md to be extended). Answering a question about the actual future needs a model fitted on the most recent data. quantlab locks the most recent part of every dataset as a one-shot holdout that exploration code can never read (docs/03-methodology.md, ADR 0003). A live forecast therefore collides with the lockbox.

The lockbox exists to stop researchers from choosing among ideas after seeing how they did on data meant for the final check. A live forecast is not an evaluation: it scores nothing. But fitting on the holdout range exposes it. A user who later compares the forecasts with what happened, or who keeps fitting new models on recent data, gains information about the holdout before the one-shot check.

Options put to the user on 2026-12-10:
1. Live forecasts only after the exploration verdict, with the exposure recorded.
2. Live forecasts only after the holdout has been spent.
3. Live forecasts only from data ingested after the holdout boundary was set.

## Decision

Option 1. A model may be fitted on all of a dataset's data, holdout range included, **only to produce a forecast for dates after the last observation** and only under these rules:

- **Only a model from an evaluated hypothesis.** The forecast comes from the frozen configuration of a hypothesis that has an exploration verdict, whatever the verdict. Every forecast states that verdict, and the holdout verdict if there is one.
- **A separate, recorded access path.** A live fit reads through a dedicated scope, as the holdout evaluation does, and never through exploration code. The scope is single-purpose: it returns forecasts for future dates only and no evaluation, score or comparison of any kind. Each use writes a ledger row of a new kind (`live`), counted in no family's trial count.
- **The exposure is recorded and shown.** The first live fit on a dataset marks its holdout as exposed for that hypothesis's family. That hypothesis can still spend its holdout. The holdout evaluation and every report then state that the holdout range was read for live forecasting before the check, and when.
- **No looking back through this door.** A live forecast never shows past forecasts against outcomes inside the holdout range. A record of how well forecasts did comes only from the exploration evaluation, or from forecasts whose target dates fall after they were made: an honest record of their own.

## Alternatives considered

- **Option 2 (after the holdout is spent):** strictest. Rejected by the user because the first answer to a new question would need the full lifecycle, including the one-shot holdout, before it could be given.
- **Option 3 (only data after the boundary):** leaves the lockbox untouched, but needs months of new data before a forecast can be fitted, and fits on a short sample.
- **A flag to read the holdout:** rejected outright (AGENTS.md: no bypass of the lockbox).

## Consequences

- Questions about the future can be answered as soon as an exploration verdict exists, and every answer carries the evidence for its model.
- A family whose holdout was exposed for live use reports that its holdout check is weaker. Readers of a later *supported* verdict see this stated, not hidden.
- New code: the `live` scope and ledger kind, the exposure mark (like `holdout_partly_exposed`, ADR 0003 item 10), reporting, and tests showing that the live path returns no score and cannot return a value for a date inside the holdout range.
- Revisit if users start to compare live forecasts with outcomes informally to choose models: that is evaluation by another route, and would argue for option 2.

## Implementation notes (2026-12-11)

- `quantlab.research.live.live_forecast`, CLI `quantlab hypothesis forecast <id>`, tool `forecast_live` (side effect `write-record`).
- **The live ledger is its own append-only table, `live_forecast`** (metadb migration 5), not a `trial` row of kind `live`. The trial table's `scope` CHECK admits only `exploration` and `holdout`. Keeping live use out of that table also means that no trial-counting or selection query can include it by accident. Rows are written `started` before any data is read and closed `finished` or `failed`; triggers forbid deletes and changes to closed rows.
- Data is read through `lockbox.LiveScope`, which permits one dataset while its session is open. The static test that only the lockbox module subclasses `AccessScope` now lists two scopes.
- The forecast is the engine's `forecast_at` at the last row of the latest snapshot: the same training window and per-model seed the walk-forward driver uses at a refit row. A test checks they agree.
- Exposure: when the read reaches the holdout range, every hypothesis of the family on that dataset that has not spent its holdout gets one `holdout_exposed_live` event, and each read is a `live_read` lockbox event. A later holdout evaluation (strategy or forecast) adds a reason saying so, and the report shows it.
- Scoring matured live forecasts (the "honest record of their own") was added on 2026-12-12: `live.track_record`, `quantlab hypothesis track-record`, tool `forecast_track_record`. Outcomes are read through a `LiveScope` (lockbox event `live_scored`); they lie after each forecast was made, as this ADR allows. One forecast counts per last observation; the independent subset is chosen greedily one horizon apart; nothing is a trial. Volatility (`realised_variance`) forecasts were added the same day: outcome the realised variance over the horizon, summarised by `calibration.volatility_track_record` (realised over forecast variance, QLIKE, and coverage of the implied one-standard-deviation and 90% bands under a normal reading, with Wilson intervals on the independent subset).

## Addendum, 2026-12-14: live signals for strategy hypotheses

The user asked for a forward record of the 200-day exit rule (H-2026-0022, H-2026-0027). Live signals extend this ADR to strategy hypotheses with the same rules: `research/live_signal.py`, `quantlab hypothesis signal`, a `live_signal` table (metadb migration 6; written `started` before any data is read, closed `finished` or `failed`, no deletes or changes to closed rows), a `LiveScope` read, the same `holdout_exposed_live` exposure event, and no date argument. The output is the position the frozen rule takes after the last observation: per instrument the signal score, the engine's target weight (same signal, transform, eligibility filter and portfolio rule as the backtest engine; a test checks they agree) and whether that is in the market. Nothing is scored yet; a track record (forward returns of the recorded positions against buy and hold) is left until enough signals exist. A live signal is a research record and never an order: quantlab has no broker connection.

The routine (`scripts/desk_daily.sh`) records one for each ID in `signals.txt`. To keep such a record fresh when the bill rate lags, `quantlab data excess --carry-rate` carries the last bill value past the French file's end (an estimate the card states; the signal itself reads only the price), and `quantlab data excess --dataset-id X` rebuilds a derived dataset with its recorded settings, so a refresh entry `excess:X` works.
