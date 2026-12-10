# 0009 How forecasts are evaluated and counted

Date: 2026-12-09
Status: accepted

## Context

`docs/05-engines.md` describes the forecast evaluation engine in outline. Building it required choices the outline leaves open, and several of them affect what a reported "skill" means.

## Decision

- **Timing.** A decision at bar t forecasts the target over bars t+1 to t+h. A model fitted at bar t receives a point-in-time view bound to t, so the last label it can construct is the one for decision t-h. The gap between training labels and the forecast is therefore structural.
- **Common sample.** A cell (date, instrument) is scored only where the realised target is finite and every model in the spec produced a forecast. Each model's coverage and the number of dropped cells are reported. Comparing models on different samples would let coverage masquerade as skill.
- **Unit of inference.** Tests run on per-period cross-sectional mean losses, one number per date and model. Instruments are not treated as independent observations.
- **Tests.** Diebold-Mariano with the Harvey-Leybourne-Newbold correction at the forecast horizon, one-sided and two-sided; Clark-West where the benchmark is nested in the model; the model confidence set across all models, with a block of at least twice the horizon.
- **Variance targets are judged on QLIKE.** Squared error of a variance forecast is a fourth power of returns; under realistic volatility clustering its loss differential has no finite variance and its test is unreliable (seen in the calibration suite). Variance forecasts must be strictly positive.
- **Benchmarks.** The benchmark must be a baseline for the target. For variance that includes GARCH(1,1) and HAR as well as the naive forecasts, so a new volatility model can be held against a serious standard.
- **Parameters at fit, conditioning data at prediction.** Models estimate at refit times and read the latest data at each decision. Gradient boosting runs on one thread so results do not depend on core count.
- **One spec, one trial; several models, several chances.** A forecast spec is one ledger trial. Because a spec with K candidate models offers K ways to pick a winner, a forecast *hypothesis* names exactly one model and one score, and its multiple-testing count is the number of candidate (non-benchmark) models across all counted forecast trials in the family.
- **Statistical skill is not economic value.** Forecast verdicts say whether a model's loss is lower than the benchmark's. They say nothing about trading profit; that needs a strategy hypothesis with costs.

## Alternatives considered

- Pooling all cells as independent observations: overstates precision when instruments are correlated.
- Scoring each model on its own available sample: biased toward models that abstain on hard cases.
- Counting a multi-model spec as one trial for hypothesis purposes: undercounts selection.

## Consequences

- Skill figures are comparable across models within a run, and conservative about cross-sectional dependence.
- A model that produces forecasts late (long warm-up) shrinks the sample for all models in the spec.
- Quantile forecasts were added on 2026-12-10: target `return_quantiles`, `quantile_score` (twice the mean pinball loss, approximating the CRPS), calibration by level, Kupiec coverage and PIT uniformity. Conditional coverage (Christoffersen 1998) and full density forecasts are not built. The economic-value bridge to the backtester was added the same day (the `forecast` signal and rule `vol_target`; docs/05-engines.md). Hyperparameter tuning inside training windows was added on 2026-12-10 (ADR 0003, tuning addendum).
