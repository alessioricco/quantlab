# 0013 A Sharpe-difference primary metric, and how its power is estimated

Date: 2026-12-14
Status: accepted (the user asked for a test of "fewer big losses" rules on 2026-12-14)

## Context

The user wants to know when to be cautious with the S&P 500 and the Nasdaq. Their goal is fewer big losses, not more return. The first design, a 200-day moving-average exit on the US market from 1927 (H-2026-0022), used `net_alpha` against buy and hold. That asks whether the rule earned more than its average market exposure explains. A rule that cuts risk and return in proportion scores zero there, though it may be exactly what the user wants. The existing `net_sharpe` tests a strategy's own Sharpe ratio against zero, not against a baseline.

The statistics engine already had the Ledoit and Wolf (2008) HAC test of a difference of two Sharpe ratios (`engines.stats.sharpe.sharpe_difference_test`), with known-answer and calibration tests.

## Decision

- **New strategy metric `net_sharpe_difference`:** the annualised Sharpe ratio of the strategy's net returns minus the baseline's, with per-period standard deviations of divisor T, as in the paper. A baseline is required. The only test is `hac`, which is the Ledoit-Wolf delta-method test on the paired returns, annualised by the square root of the periods per year. The engine's deviations from the paper apply: a Bartlett kernel instead of their prewhitened QS kernel, and HAC inference that can over-reject in small samples with fat tails. On decades of daily data the second matters little.
- **Power without running the strategy.** The noise of a Sharpe difference depends on how closely the two return series move together, and that is unknown until the strategy runs. Running it to find out would be a free look at the result. So `power` runs only the baseline, as for the other baseline metrics, and uses Memmel's (2003) variance of the difference of two Sharpe ratios under IID normal returns, `(2 - 2 rho + (SR_a^2 + SR_b^2 - 2 SR_a SR_b rho^2) / 2) / T` per period, at `SR_a = SR_b =` the baseline's (the null).
  - The headline and the "likely inconclusive" flag assume **rho = 0**, the most cautious case.
  - The detectable difference at rho = 0.5, 0.8 and 0.9 is also reported, so the user can judge.
  - For a rule that holds one market a share p of the time and cash otherwise, the correlation with buy and hold is about sqrt(p). This is stated as guidance, not computed.

## Alternatives considered

- **Assume a typical correlation for the headline.** Rejected: any figure would be a guess that flatters some designs. The cautious headline plus a table keeps the guess with the user.
- **Estimate the correlation from the signal alone.** Rejected: for a timing rule, the signal plus the baseline's returns is the strategy's return series, so it would be running the strategy.
- **The Ledoit-Wolf studentised block bootstrap.** Not built. The paper recommends it for small samples. Revisit if this metric is used on short histories.

## Consequences

- "Less risk for the same return" ideas can be registered with a claim in Sharpe units.
- The power check for this metric is conservative by construction. Expect "likely inconclusive" at rho = 0 even when the table shows a well-powered test at realistic correlations, and read the table.
- IID normality understates the variance when returns are fat-tailed or volatility clusters. The evaluation's HAC standard error does not make that assumption, so a power estimate can be optimistic at a given correlation.
