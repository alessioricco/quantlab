# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Stationary bootstrap index generation.

Source: Politis, D. N. and Romano, J. P. (1994), "The Stationary Bootstrap", Journal of
the American Statistical Association 89(428), 1303-1313. Resampled series are built from
blocks whose starting points are uniform on the sample and whose lengths are geometric
with mean ``block`` (restart probability p = 1/block); blocks wrap around the end of the
sample, which makes the resampled series stationary conditional on the data.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from quantlab.engines.stats.types import StatsInputError


def stationary_bootstrap_indices(
    n: int, block: float, n_boot: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Return an ``[n_boot, n]`` array of resampling indices into ``range(n)``.

    ``block`` is the expected block length (>= 1). ``block == 1`` gives the i.i.d.
    bootstrap. Each row is one stationary-bootstrap resample.
    """
    if n < 1 or n_boot < 1:
        raise StatsInputError("n and n_boot must be positive")
    if not np.isfinite(block) or block < 1.0:
        raise StatsInputError("expected block length must be >= 1")
    p = 1.0 / block
    restart = rng.random((n_boot, n)) < p
    restart[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, n))
    # Position of the most recent restart at or before each column.
    cols = np.arange(n)
    last = np.maximum.accumulate(np.where(restart, cols, -1), axis=1)
    base = np.take_along_axis(starts, last, axis=1)
    return (base + (cols - last)) % n
