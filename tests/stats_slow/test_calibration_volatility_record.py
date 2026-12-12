# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""The volatility track record on simulated returns with a known variance (slow).

With i.i.d. normal returns and the true variance as the forecast, the realised-to-
forecast variance ratio is near 1 and the implied one-standard-deviation and 90% bands
cover their nominal share of h-bar returns (within four binomial standard errors). A
forecast at half the true variance shows a ratio near 2 and bands that cover too little,
which Kupiec's test rejects.
"""

from __future__ import annotations

import numpy as np
from stats_sim import tolerance

from quantlab.engines.forecast.calibration import volatility_track_record


def _simulate(n: int, h: int, sigma: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, sigma, size=(n, h))
    return (r * r).sum(axis=1), np.prod(1.0 + r, axis=1) - 1.0


def test_a_correct_variance_forecast_is_unbiased_and_covers_nominal() -> None:
    for h, sigma in ((1, 0.02), (5, 0.01), (30, 0.005)):
        n = 4000
        y, ret = _simulate(n, h, sigma, seed=900 + h)
        f = np.full(n, h * sigma**2)
        rec = volatility_track_record(y, f, ret)
        assert abs(rec["variance_ratio"] - 1.0) < 4.0 * np.sqrt(2.0 / (h * n)), (h, rec)
        for key, e in rec["intervals"].items():
            nominal = e["nominal"]
            assert abs(e["coverage"] - nominal) <= tolerance(nominal, n), (h, key, e)


def test_a_too_low_forecast_shows_a_ratio_near_two_and_is_rejected() -> None:
    n, h, sigma = 2000, 1, 0.02
    y, ret = _simulate(n, h, sigma, seed=917)
    f = np.full(n, 0.5 * h * sigma**2)
    rec = volatility_track_record(y, f, ret)
    assert 1.85 < rec["variance_ratio"] < 2.15
    for e in rec["intervals"].values():
        assert e["coverage"] < e["nominal"]
        assert e["kupiec_p"] < 1e-6
