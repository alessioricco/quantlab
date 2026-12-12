# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""A custom signal: five-bar reversal, written against the sandbox view.

Register it, then name the printed reference in a spec:
    quantlab signal register examples/signals/reversal5.py --name reversal5
    signal: {name: "custom:<hash>"}

`view` offers the same read methods as built-in signals get: window(name, lookback),
latest(name), returns(lookback), prices(lookback). It can only see data knowable at the
decision time; there is no way to ask for a later row.
"""

import numpy as np

LOOKBACK = 5


def signal(view, params):
    r = view.returns(LOOKBACK)
    if r.shape[0] < LOOKBACK:
        return np.full(r.shape[1], np.nan)
    return -(np.prod(1.0 + np.nan_to_num(r, nan=0.0), axis=0) - 1.0)
