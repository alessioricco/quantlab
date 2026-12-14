# 05 Engines: backtest, forecast evaluation, models, simulation

Engines execute declarative specs deterministically. They know nothing about language models. The statistical toolkit they rely on is listed in `03-methodology.md`.

## Shared conventions

- **Time:** all timestamps UTC and timezone-aware. A daily bar's time is the session close.
- **Decision and execution:** a decision made with information up to time t is executed no earlier than the next available price after t. For daily data the default is: signal from the close of day t, trade at the close of day t+1. Alternatives (next open, same-close with an explicit "optimistic" label) are options on the spec and are named in every report.
- **Returns** are simple returns for accounting and log returns only where a method requires them; the choice is explicit in each function.
- **Annualisation** uses the dataset's periods per year from the calendar, stated in the result.
- **Missing data** is never forward-filled silently. Each spec states its policy; the default is that an asset without a price on a date cannot be traded that date and its position is carried at the last valid mark, flagged.
- **Seeds** are spec inputs.

## Backtest engine

### Pipeline

```
PIT data ─▶ signal(s) ─▶ portfolio construction ─▶ target weights ─▶ execution model ─▶ positions
                                                                                         │
                         metrics ◀── net returns ◀── costs ◀── trades ◀──────────────────┘
```

- **Signal:** a registered function `(pit, params) -> score per instrument` evaluated at each rebalance time. Built-in signals cover common transformations (momentum over a window with a skip, reversal, moving-average relations, volatility, cross-sectional rank and z-score, carry where data allows). Custom signals are sandbox-defined and referenced by name and content hash.
- **Portfolio construction:** registered rules: long-short quantiles, rank-weighted, signal-proportional, volatility-scaled, with constraints (gross and net exposure, per-name cap, sector neutrality where sector data exists). Time-series (per-asset) strategies are the degenerate case of a universe of one.
- **Execution model:** lag convention; participation cap as a fraction of average volume (orders exceeding it are partially filled and the remainder carried or dropped per spec); no trading in halted or missing-price names.
- **Cost model (mandatory):** fixed commission; proportional half-spread, constant or estimated from data; market impact as a function of trade size relative to volume (square-root form with a coefficient); short borrow cost; financing on leverage. Each has explicit parameters and the report restates them. A `cost_stress` robustness check reruns at multiples of the base costs and reports the break-even cost.
- **Accounting:** positions, trades, cash, and profit and loss reconcile exactly each period: start value plus profit and loss minus costs equals end value. A test asserts the identity on every run in the test suite, and the engine asserts it at runtime in debug mode.

### Outputs

Per-period gross and net returns, positions, trades, turnover, costs by component; summary metrics (annualised return and volatility, Sharpe and Sortino, maximum drawdown and its duration, hit rate, skewness and kurtosis, turnover, average holding period, exposure statistics); attribution against baseline and against available factor returns (alpha and betas with HAC errors; factor attribution is requested per strategy hypothesis and computed at evaluation, `research/attribution.py`, supplementary only); a capacity estimate (the capital at which impact costs erase half the net return, under the cost model); subperiod tables.

### Implementation notes

- Vectorised over the panel where the logic allows; an event-style loop over rebalance dates otherwise. Correctness before speed. The two modes, where both exist for the same strategy, are tested against each other.
- Write the engine in-house. It is a few hundred lines when specs are declarative, and owning it is what allows the timing and accounting guarantees. If an external backtesting library is ever proposed, it must pass the same known-answer and perturbation tests, by ADR.

## Forecast evaluation engine

The user's stated aim is validating forecasting tools, so this engine is as central as the backtester.

### Forecast specification

```yaml
target: { series: realised_volatility_5d | return_1d | direction_1d | custom, definition: ... }
horizon: 5d
models: [ baseline:random_walk, baseline:ewma, garch11, gbm:vol_features_v2 ]
features: { ...point-in-time feature definitions or a registered feature set... }
scheme: { kind: walk_forward, window: expanding | rolling(1000), refit_every: 21, gap: horizon }
forecast_type: point | quantiles([0.05,0.5,0.95]) | distribution | probability
scoring: [ mse, qlike, crps, pinball, log_score, brier ]   # appropriate to type and target
comparison: { benchmark: baseline:ewma, tests: [diebold_mariano, model_confidence_set] }
```

### Model interface

```python
class Forecaster(Protocol):
    def fit(self, pit: PIT, train_index: Index, spec: ForecastSpec, seed: int) -> FittedState
    def predict(self, pit: PIT, state: FittedState, at: datetime) -> Forecast
```

**As built** (see `docs/adr/0009-forecast-evaluation.md`): `fit(view, spec, seed) -> state` and `predict(view, state) -> array`, where `view` is the point-in-time view bound to one decision time; the walk-forward driver owns the clock, and models are abstract base classes in `quantlab.engines.forecast.interface` with implementations in `quantlab.models`.

`fit` sees only data known as of the end of its training window. `predict` at time t sees only data known at t. The walk-forward driver owns the clock. Fitted states are serialisable and stored with the run.

### Baselines (always included)

A forecasting claim is meaningless without the right naive comparison. Provide and default to: zero or historical-mean return; random walk (last value) for levels and volatility; exponentially weighted moving average; AR(1); GARCH(1,1) and a simple heterogeneous autoregressive model for volatility; climatological frequency for direction. The agent must include the standard baseline for the target and may not report a model's skill without it.

### Scoring and comparison

- Use scoring rules that are proper for the forecast type. For volatility, use loss functions robust to noise in the volatility proxy (squared error and QLIKE). For direction, Brier score and log loss, with accuracy only as a secondary description.
- Report skill relative to the benchmark, with a confidence interval, and the comparison tests listed in the methodology. Overlapping multi-period forecasts need HAC adjustment; the driver handles it from the horizon.
- Calibration diagnostics are part of every distributional or probability forecast report.
- **Economic value** (optional, clearly separate): translate forecasts into a simple, pre-specified trading or allocation rule and run it through the backtest engine with costs. Statistical skill and economic value are reported side by side and neither substitutes for the other. Built as the `forecast` signal (`research/forecast_signal.py`: a registered model walked forward inside the backtest, scores equal to the forecast engine's) and rule `vol_target`; direction trades through rule `sign` with a dead band. Rule `long_flat` holds a fixed slice per instrument, long or in cash, for timing rules such as a moving-average exit.

### Hyperparameters

Tuning happens inside each training window by purged cross-validation or a nested walk-forward, never on the evaluation path. Every tuned configuration evaluated on real data is a ledger trial. The spec records the search space and budget; the run records what was chosen at each refit.

Built (`engines/forecast/tuning.py`). A model reference in a forecast spec takes `search: {grid, max_candidates, cv, folds, embargo, score}`. The grid is explicit and its Cartesian product must fit the budget (at most 64; never sampled). `cv` is `purged_kfold` (López de Prado 2018, ch. 7; embargo defaults to the horizon) or `nested_walk_forward`; `score` defaults to the first of the spec's scores usable for tuning the target (QLIKE only, for variance). Only hyperparameters a model declares `tunable` can be searched (HAR: lags; gradient boosting: five of its settings); a model is tunable only if it implements `WindowForecaster` (`fit_rows` / `predict_rows`), so that a fit on a subset of the window's decisions uses only their labels. Ties go to the earlier configuration in grid order; a refit whose window is too short to split uses the first configuration and is reported as unranked. The run stores, for each refit, the configuration chosen and every candidate's cross-validation loss (`results.json`, key `tuning`). A tuned spec is one ledger trial, and a tuned model one selection opportunity; the reason is in ADR 0003's tuning addendum.

## Models package

Forecaster implementations and their lifecycle.

- **Tiers:** baselines (above); classical (ARIMA-family, GARCH-family, regressions with regularisation, state-space); machine learning (gradient-boosted trees, random forests); neural (small MLP or sequence models, optional extra requiring PyTorch); pre-trained time-series foundation models run locally (optional; evaluate current options and their licences by ADR before adding one, and treat any model whose training data may include the evaluation period as contaminated for that period).
- **Registry:** each model definition has an ID, code hash, default hyperparameters, required features, and declared forecast types. Fitted instances are stored under `models/` with their training data snapshot and window.
- **Training jobs** run through the job system with CPU, memory, and wall-time limits; GPU is used if present and configured. Training is seeded; where a library cannot guarantee bit-level determinism on GPU, the run is flagged and tolerance-based reproducibility is used.
- **Custom models** written in conversation are sandbox-defined classes implementing `Forecaster`, registered by content hash after passing an automatic conformance test (fits and predicts on synthetic data; passes the perturbation test for look-ahead).

## Simulation engine

For asking "what would this strategy or model do in worlds like, and unlike, the one we observed".

| Tool | What it does |
|---|---|
| **Known-truth worlds** | Run any experiment spec on a synthetic generator from `04-data.md` with chosen parameters. Used to check that a method can find an effect of a given size, and to show the distribution of best-of-N backtests under pure noise. |
| **Bootstrap histories** | Stationary block bootstrap of the observed return panel (preserving cross-sectional dependence) to produce alternative histories; distribution of a strategy's metrics across them. |
| **Parametric Monte Carlo** | Fit a specified process to data (for example a GARCH or regime-switching model) and simulate forward paths; distribution of outcomes, drawdowns, time under water. |
| **Scenario and stress** | Replay named historical episodes; apply specified shocks to returns, volatility, correlations, spreads, and liquidity. |
| **Cost and capacity sweeps** | Grid over cost parameters and capital. |
| **Overfitting demonstration** | Given a family's trial count and return characteristics, simulate how good the best result would look if nothing were real, and place the actual result in that distribution. |

Simulation specs are declarative like the others; runs are recorded (in the synthetic ledger when no real data is touched). Path counts and seeds are explicit. Results report Monte Carlo standard errors so the user can tell simulation noise from signal.

## Performance and scale

Target: a daily cross-sectional backtest over 1,000 instruments and 25 years completes in seconds to a few tens of seconds on a laptop; a walk-forward evaluation of a gradient-boosted model with monthly refits in minutes. Profile before optimising. Parallelise across independent units (bootstrap replications, walk-forward folds, parameter variants) with a process pool and seeded streams; results must not depend on worker count.
