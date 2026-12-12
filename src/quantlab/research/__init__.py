# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Research layer: hypotheses, the trial ledger, evaluation, reports.

Importing it registers the ``forecast`` signal with the backtest engine
(``quantlab.research.forecast_signal``), so any backtest spec run through this layer can
name it.
"""

from quantlab.research import forecast_signal as _forecast_signal  # noqa: F401  (registers "forecast")
