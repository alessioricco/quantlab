# 0010 Live forecasts: when a model may read the locked holdout to forecast the future

Date: 2026-12-10
Status: accepted (decided by the user; not yet implemented)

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
