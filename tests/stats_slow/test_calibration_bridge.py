# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The forecast-to-trading bridge on known-truth worlds.

The economic test of a volatility forecast is the one of Moreira and Muir (2017),
"Volatility-Managed Portfolios", Journal of Finance 72(4): regress the volatility-managed
strategy's returns on the unmanaged strategy's and test whether the intercept (alpha) is
positive. Here the managed strategy is rule ``vol_target`` fed by a GARCH(1,1) forecast;
the unmanaged one is the same rule fed by the expanding historical mean of variance
(nearly constant exposure), with the same costs, so the only difference is the forecast.

* Size: with constant volatility there is nothing to time. The one-sided HAC test of the
  alpha must not reject more often than its nominal rate (four binomial standard errors
  of tolerance).
* Power: with persistent volatility regimes (calm at 0.6% a day, storms at 3%, each
  lasting months) and a constant expected return (no risk-return trade-off to give
  back), timing volatility earns a positive alpha in every sample, and over twenty years
  the test finds it in most of them (over ten years, in about half: 3 of 6 on
  2026-12-10). With the moderate dispersion of a typical GARCH(1,1) the alpha is real but
  small: over ten years it was detected in 1 sample of 6 (2026-12-10), a reminder that
  this test can lack power and that the power estimate must be read before spending a
  trial.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from stats_sim import tolerance

from quantlab.data.pit import synthetic_panel
from quantlab.domain.specs import BacktestSpec
from quantlab.engines.backtest.engine import run_backtest
from quantlab.engines.stats import hac

ALPHA = 0.05


def strategy(model: str, **hyper: Any) -> BacktestSpec:
    return BacktestSpec(
        dataset="memory",
        period={"start": "2000-01-01", "end": "2040-01-01"},  # type: ignore[arg-type]
        signal={  # type: ignore[arg-type]
            "name": "forecast",
            "params": {
                "model": model,
                "target": "realised_variance",
                "min_train": 250,
                "refit_every": 63,
                **hyper,
            },
        },
        portfolio={"rule": "vol_target", "target_vol": 0.1, "gross_exposure": 3.0},  # type: ignore[arg-type]
        costs={"commission_bps": 1.0, "half_spread_bps": 1.0},  # type: ignore[arg-type]
    )


MANAGED = strategy("garch11", **{"model.min_obs": 200})
UNMANAGED = strategy("historical_mean")


def alpha_p(ret: np.ndarray) -> tuple[float, float]:
    """Annualised alpha of the managed strategy on the unmanaged one, and its one-sided
    HAC p-value (alpha > 0)."""
    import quantlab.research  # noqa: F401  # pyright: ignore[reportUnusedImport]  (registers "forecast")

    panel = synthetic_panel(ret)
    managed = run_backtest(panel, MANAGED).net
    unmanaged = run_backtest(panel, UNMANAGED).net
    first = 260  # both strategies have positions from here on
    ols = hac.hac_ols(managed[first:], unmanaged[first:])
    t = float(ols.tvalues[0])
    from scipy.stats import norm

    return float(ols.params[0]) * 252, float(norm.sf(t))


def regime_returns(seed: int, n_days: int, n_assets: int) -> np.ndarray:
    """Two volatility regimes per asset (daily vol 0.006 and 0.03), switching with
    probability 1/120 a day; constant mean 0.0004 a day."""
    rng = np.random.default_rng(seed)
    state = np.zeros(n_assets, dtype=bool)
    out = np.empty((n_days, n_assets))
    for i in range(n_days):
        state ^= rng.random(n_assets) < 1 / 120
        vol = np.where(state, 0.03, 0.006)
        out[i] = 4e-4 + vol * rng.standard_normal(n_assets)
    return out


def test_no_alpha_from_timing_constant_volatility() -> None:
    n_seeds = 30
    rejects = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(9000 + seed)
        ret = 3e-4 + 0.01 * rng.standard_normal((1500, 2))
        _, p = alpha_p(ret)
        rejects.append(p < ALPHA)
    rate = float(np.mean(rejects))
    assert rate <= ALPHA + tolerance(ALPHA, n_seeds), rate


def test_timing_volatility_regimes_earns_alpha() -> None:
    n_seeds = 6
    found = []
    alphas = []
    for seed in range(n_seeds):
        a, p = alpha_p(regime_returns(9100 + seed, 5000, 2))
        alphas.append(a)
        found.append(p < ALPHA)
    assert min(alphas) > 0.0, alphas  # the sign is right in every sample
    assert float(np.mean(found)) >= 4 / 6, (found, alphas)
