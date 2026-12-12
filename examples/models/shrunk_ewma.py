# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""EWMA variance shrunk toward the training window's long-run variance.

A custom forecasting model, written against the sandbox view. Register it, then name the
printed reference in a forecast spec:

    quantlab model register examples/models/shrunk_ewma.py --name shrunk-ewma
    models: [{name: random_walk}, {name: "custom:<hash>", params: {shrink: 0.3}}]

The interface (``model/v1``):

    fit(view, spec, seed) -> state      # state: plain data (numbers, arrays, lists, dicts)
    predict(view, state)  -> float64 array of shape [N]; NaN = no forecast

``view`` sees only data knowable at the decision time; ``spec`` is a read-only mapping
(target, horizon, window, rolling_size, min_train, refit_every, params). The fitted state
stays inside the sandbox; quantlab only ever sees a digest of it.
"""

import numpy as np

TARGETS = ("realised_variance",)
DEFAULTS = {"lam": 0.94, "shrink": 0.2}
MIN_HISTORY = 30


def fit(view, spec, seed):
    # Long-run variance per instrument from the training window (returns only: nothing
    # here reaches past the decision time, and no label is needed).
    if spec["window"] == "rolling" and spec["rolling_size"]:
        r = view.returns(spec["rolling_size"])
    else:
        r = view.returns(view.index + 1)
    long_run = np.nanmean(r**2, axis=0)
    return {
        "long_run": np.where(np.isfinite(long_run) & (long_run > 0), long_run, np.nan),
        "lam": float(spec["params"]["lam"]),
        "shrink": float(spec["params"]["shrink"]),
        "horizon": int(spec["horizon"]),
    }


def predict(view, state):
    r = view.returns(MIN_HISTORY)
    n = r.shape[1]
    if r.shape[0] < MIN_HISTORY:
        return np.full(n, np.nan)
    weights = state["lam"] ** np.arange(r.shape[0] - 1, -1, -1)
    sq = np.nan_to_num(r, nan=0.0) ** 2
    ewma = (weights[:, None] * sq).sum(axis=0) / weights.sum()
    blend = (1.0 - state["shrink"]) * ewma + state["shrink"] * state["long_run"]
    out = state["horizon"] * blend
    return np.where(np.isfinite(out) & (out > 0), out, np.nan)
