# 0002 Point-in-time access through dense panels and per-date views

Date: 2026-12-09
Status: accepted

## Context

`docs/04-data.md` requires that research code can read data only as knowable at the simulated clock, and that exploration code cannot read the holdout. It also allows engines to pre-materialise a panel for speed. The design had to make both rules structural and still run a 1,000-instrument, 25-year backtest in seconds.

## Decision

- `data.pit.load_panel` builds one dense `[T, N]` panel per experiment. Signal and model code never receives the panel; it receives `panel.view(t)`, a `PITView` that returns only rows up to `t`, masks any cell whose `knowledge_time` is after the decision time, and hands out read-only arrays.
- **Decision time** for bar `t` is the bar end plus `decision_delay` (default one hour). A bar is visible at decision `t` iff its `knowledge_time` is not later.
- **Returns are point-in-time by construction**: `ret[t] = (close[t] * split[t] + dividend[t]) / previous valid close - 1` uses only the corporate actions effective on bar `t`. Adjusted price levels are derived from these returns as of the view's own date, so no later split or dividend leaks into earlier prices.
- **Features** (fundamentals, alternative data) are joined as-of: each cell holds the latest reference period's latest vintage known at that decision time.
- **Missing bars are never forward-filled.** The cell is NaN, the instrument cannot be traded, an existing position is carried at the last mark, and the whole move accrues when a price reappears.
- **The holdout boundary lives in the data store** (`lockbox.json` per dataset, set by policy at first ingest, only ever moved forward). `load_panel` reads it itself, so a caller cannot pass a more permissive boundary. Exploration scope raises `LockboxViolation` for any read reaching the boundary. The only scope that permits it is `research.lockbox.HoldoutScope`, built from a single-use token; a test asserts no other subclass of `AccessScope` exists.
- **The session calendar is the union of bar times in the dataset.** There is no separate calendar table yet.
- `synthetic_panel` builds an in-memory panel from a return matrix for simulations and property tests; it is always marked synthetic.

## Alternatives considered

- Query the store at every decision date: simplest to reason about, far too slow.
- Trust signal code to slice correctly: this is exactly the "by care" approach the methodology rejects.
- Keep the boundary in the metadata database: then the data layer would depend on a caller to pass it in.

## Consequences

- The perturbation tests (`tests/data/test_pit.py`, `tests/engines/test_bt_engine.py`) can assert bit-identical output before any cut-off for every built-in signal.
- Memory grows with `T * N * fields`; fine for daily data, to be revisited for intraday.
- Python cannot truly hide the panel from in-process code. Model-written code must run in the sandbox (M9), which will talk to this API over a socket.
- Bars are assumed not to be revised (duplicate `(instrument, event_time)` keys are rejected at ingest). Revisions are supported for features and macro series.
