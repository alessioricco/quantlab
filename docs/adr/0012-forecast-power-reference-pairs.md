# 0012 Forecast power from reference pairs, not the benchmark alone

Date: 2026-12-12
Status: accepted (the user asked for this fix on 2026-12-12 after the 1-day BTC desk question)

## Context

Before a forecast hypothesis is registered, `estimate_forecast_power` tells the user the smallest skill the registered test could detect. It must not run the candidate: seeing the candidate's losses before the claim is frozen would be a look at the result (ADR 0009).

Until now it walked only the benchmark forward and used the Newey-West standard error of the benchmark's own loss, over its mean, in place of the standard error of the skill. The skill's standard error comes from the benchmark-minus-candidate loss differential. Two forecasts of the same target share most of their loss (both are poor on volatile days), so the differential varies far less than either loss.

On the user's BTC desk hypotheses the old figure was 10.3 times the standard error the evaluation measured for 1-day range forecasts, 6.1 times at 7 days, 5.1 times for 30-day ranges and 1.5 times for 30-day volatility. As a result the desk told the user that H-2026-0008 was "likely to be inconclusive"; the test found the effect, with a 95% interval of 1.0% to 2.7%. On GARCH worlds the old figure was 9 to 10 times too large for range forecasts at every horizon. Verdicts were never affected: they use the standard error measured by the evaluation.

## Decision

- **Reference pairs.** The power probe walks forward the benchmark and two stand-in models for the same target, with default parameters, in one uncounted `baseline` run. Each benchmark-minus-stand-in differential gives a standard error; the larger, more cautious one is used.
- **Stand-ins are fixed per target** (`POWER_REFERENCES`). The first two names that are neither the candidate nor the benchmark are used:
  - `realised_variance`: ewma, garch11, ar1, historical_mean, har;
  - `return_quantiles`: gaussian_ewma, gaussian_garch, fhs_ewma, historical_quantiles;
  - `return`: historical_mean, ar1, zero;
  - `direction`: climatology.
- **Why HAR comes last:** its unconstrained regression can forecast near-zero variance on short training windows, and QLIKE then blows up. As a stand-in it gave 2.2 times the measured figure where the others gave 1.0 to 1.3.
- **Nothing about how the stand-ins scored is returned or shown.** Only their names and the resulting minimum detectable effect are returned. The run stays in the ledger as an audit record, like the old benchmark-only probe.
- **Fallback:** with no stand-in left for the target, or with fewer than 30 paired losses, the benchmark-only figure is the estimate.
- **The old figure is still reported** (`minimum_detectable_effect_benchmark_only`, and on `hypothesis power`), so the change can be seen.

## Evidence

The ratio is the advance estimate divided by the figure the evaluation then measured. Above 1 is cautious; below 1 is optimistic.

**Real BTC desk hypotheses, standard errors compared at the same significance level:**

| Hypothesis | Ratio, reference pairs | Ratio, benchmark alone |
|---|---|---|
| 1-day range (H-2026-0008) | 1.15 | 10.3 |
| 7-day range (H-2026-0009) | 1.34 | 6.1 |
| 30-day range (H-2026-0006) | 2.15 | 5.1 |
| 30-day volatility (H-2026-0007) | 1.16 | 1.5 |

**GARCH worlds, seeds 3 and 11, minimum detectable effects:**
- **Ranges:** 0.95 to 1.25 at 1 and 5 bars; 1.2 to 2.4 at 20 bars.
- **Volatility at 5 bars:** about 1.0.
- **Volatility at 20 bars:** 0.9 for HAR and 2.2 to 2.5 for EWMA against the random walk.

**Why two stand-ins:** with a single stand-in, HAR at 20 bars came out at 0.4, which is optimistic. EWMA sits closer to the random walk than HAR does, so its differential varies less. Taking the more cautious of two stand-ins fixed that.

**The manual's 21-bar synthetic desk example:** 3.2 with reference pairs, against 8.1 with the benchmark alone.

`tests/stats_slow/test_calibration_forecast_power.py` keeps six of these cases at a ratio between 0.67 and 2.5, and never further from 1 than the old proxy.

## Alternatives considered

- **Keep the proxy and reword the warning.** Rejected: the advice would still be wrong by up to ten times.
- **Correct the proxy with a ratio learned from past evaluations.** Rejected: it would rest on a handful of evaluations and drift as the record grows.
- **Run the candidate in the probe.** Rejected: that is looking at the result before registering.
- **Perturbed copies of the benchmark as stand-ins.** Rejected: the size of the perturbation would set the answer arbitrarily.

## Consequences

- **More work in the probe:** two more models are walked forward, still uncounted and still cached by experiment hash.
- **Stand-ins related to the candidate:** they can be close relatives of it (gaussian_ewma for fhs_ewma). Their skill is not shown, but it is in the ledger. That is acceptable because the desk's tests are fixed and spec files are reviewed by the user before registration.
- **Long-horizon range forecasts:** the estimate stays cautious by about 2 to 3 times. A fix would need an estimate of how much the differential varies at low frequencies, which the reference pairs only approximate.
- **Estimates can rarely be optimistic:** a candidate much further from the benchmark than both stand-ins would get an optimistic estimate. The worst case seen was 0.9.
