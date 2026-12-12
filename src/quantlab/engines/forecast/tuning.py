# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Hyperparameter tuning inside each training window (docs/05-engines.md,
"Hyperparameters").

What it does
------------
A :class:`TunedForecaster` wraps the candidate configurations of one model (the
Cartesian product of the grid in the spec's :class:`~quantlab.domain.forecast.SearchSpec`).
At every fit time of the walk-forward it

1. takes the training window from the point-in-time view it was handed, exactly as an
   untuned model would (:func:`~quantlab.engines.forecast.interface.training_window`);
2. splits the labelled decisions of that window into test blocks, fits every candidate on
   each split's training part and scores it on the test block with a scoring rule that is
   proper for the target;
3. picks the candidate with the lowest mean loss over the folds (ties go to the earlier
   candidate in grid order);
4. refits the winner on the whole training window with the seed the driver passed and
   forecasts with it until the next refit.

Isolation from the evaluation path
----------------------------------
The only inputs of the choice are the view bound to the fit time, the spec and the seed.
A view exposes nothing knowable after its decision time, the tuner holds no reference to
the panel, to realised targets of the evaluation sample or to earlier forecasts, and it
keeps no state between refits. The choice at a refit is therefore a function of data up
to that refit alone, and the out-of-sample forecasts the driver scores cannot influence
it. The perturbation test in ``tests/engines/forecast/test_fc_tuning.py`` checks this
end to end: altering every return after bar T leaves the choices at refits up to T and
the forecasts at decisions up to T bit-identical.

Cross-validation splits
-----------------------
The decision at row ``s`` of a window of ``L`` rows has the label over rows
``s+1 .. s+h``; the last ``h`` rows have no label yet. The cross-validated sample is the
decisions ``w .. L-h-1``, where ``w`` is the largest warm-up of the candidates (rows
without a complete feature lookback), so that every candidate is scored on the same
decisions. Splits come from ``quantlab.engines.stats.splits``:

* ``purged_kfold``: purged k-fold cross-validation with embargo, López de Prado, M.
  (2018), "Advances in Financial Machine Learning", Wiley, chapter 7. The sample is cut
  into ``folds`` contiguous test blocks; a training decision is purged when its label
  window overlaps a test label window (``label_horizon = h``), and a further ``embargo``
  decisions after each block are dropped (default: ``h``). The splitter's label
  convention (a label spans ``[i, i + h]``) contains ours (``i+1 .. i+h``), so purging
  is if anything one decision wider than needed. Purging removes overlapping *labels*;
  features of the first training decisions after a block still look back into it, which
  is what the embargo is for. Raise it towards the feature lookback if that matters.
* ``nested_walk_forward``: the sample is cut into ``folds + 1`` contiguous blocks; each
  of the last ``folds`` is a test block and the training part is every decision at least
  ``h`` before it (Tashman 2000, rolling-origin evaluation, as implemented by
  ``walk_forward_splits`` with ``gap = h``). It never trains on data after a test block,
  at the price of less training data for the early blocks.

Loss of a candidate
-------------------
Within a fold the loss is the mean over the test cells (decision, instrument) where the
label is finite (and positive, for QLIKE) and every candidate that forecast anything in
the fold has a forecast, so candidates are compared on the same cells. The candidate's
cross-validation loss is the mean of its fold losses. A candidate that could not forecast
in some fold (for example too few training rows) has no loss and cannot win. If no
candidate has a loss (the window is too short to split, or nothing could be fitted), the
first candidate in grid order is used and the refit is reported as unranked.

Seeds
-----
The fit of candidate ``c`` on fold ``k`` is seeded with
``SeedSequence([seed, c, k])``, where ``seed`` is the per-model seed the driver derives
from the spec seed and ``c`` is the candidate's position in the canonical grid order
(which does not depend on the order the grid was written in). The final refit of the
winner uses ``seed`` itself, so a search whose grid holds one configuration reproduces
the untuned model bit for bit.

How tuning is counted (ADR 0003 and its forecast addendum)
----------------------------------------------------------
The family trial count measures how many ways there were to pick a winner *after seeing
evaluation results*. The configurations compared here are never shown evaluation data:
the choice is made from the training window alone and is part of the fitting procedure,
in the same sense as the regularisation path of a penalised regression. A tuned model is
therefore ONE candidate, and one selection opportunity, however large its grid; its
out-of-sample losses are those of the procedure "search this grid, then forecast", and
the comparison tests are valid for that procedure. What does count is the researcher's
choice of search: the grid, the budget, the cross-validation scheme and the tuning score
are in the spec and in its hash, so trying another grid is another spec and another
counted trial. The procedure is not free either: a search over a noisy criterion costs
accuracy, which the out-of-sample evaluation charges to the tuned model in full (the
calibration test in ``tests/stats_slow/test_calibration_tuning.py`` checks that tuning
does not manufacture skill on a world with none).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from quantlab.data.pit import PITView
from quantlab.domain.errors import SpecError
from quantlab.domain.forecast import ForecastSpec, SearchSpec, resolve_search
from quantlab.domain.specs import ParamValue
from quantlab.engines.forecast import scoring
from quantlab.engines.forecast.interface import (
    Forecaster,
    ForecastError,
    WindowForecaster,
    training_targets,
    training_window,
)
from quantlab.engines.stats.splits import Split, purged_kfold, walk_forward_splits
from quantlab.engines.stats.types import StatsInputError

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def fold_seed(seed: int, candidate: int, fold: int) -> int:
    """Seed of one candidate's fit on one fold; depends on nothing but its arguments."""
    return int(np.random.SeedSequence([seed, candidate, fold]).generate_state(1)[0])


def cv_splits(n: int, search: SearchSpec, horizon: int) -> list[Split]:
    """Train/test positions over ``n`` consecutive labelled decisions. Raises
    :class:`StatsInputError` when ``n`` is too small for the scheme."""
    if search.cv == "purged_kfold":
        embargo = horizon if search.embargo is None else search.embargo
        return purged_kfold(n, n_splits=search.folds, label_horizon=horizon, embargo=embargo)
    test_size = n // (search.folds + 1)
    if test_size < 1:
        raise StatsInputError(f"n={n} is too short for {search.folds} walk-forward folds")
    # The first test block starts at min_train + gap; the last one ends exactly at n.
    return walk_forward_splits(
        n,
        min_train=n - search.folds * test_size - horizon,
        test_size=test_size,
        gap=horizon,
    )


def _fold_forecast(
    model: WindowForecaster,
    window: FloatArray,
    spec: ForecastSpec,
    state: Any,
    test: BoolArray,
) -> FloatArray:
    out = np.asarray(model.predict_rows(window, spec, state, test), dtype=np.float64)
    if out.shape != window.shape:
        raise ForecastError(
            f"model '{model.name}' returned shape {out.shape} from predict_rows, "
            f"expected {window.shape}"
        )
    f = out[test]
    ok = f[np.isfinite(f)]
    if bool(np.isinf(f).any()):
        raise ForecastError(f"model '{model.name}' returned an infinite forecast while tuning")
    if spec.target == "realised_variance" and bool((ok <= 0.0).any()):
        raise ForecastError(
            f"model '{model.name}' returned a non-positive variance forecast while tuning"
        )
    if spec.target == "direction" and bool(((ok < 0.0) | (ok > 1.0)).any()):
        raise ForecastError(
            f"model '{model.name}' returned a probability outside [0, 1] while tuning"
        )
    return f


def cv_losses(
    candidates: tuple[WindowForecaster, ...],
    window: FloatArray,
    spec: ForecastSpec,
    search: SearchSpec,
    seed: int,
) -> FloatArray:
    """Mean cross-validation loss of every candidate on one training window (``[C]``;
    NaN for a candidate without a loss). See the module docstring for the definition."""
    if search.score is None:
        raise SpecError("the search has no tuning score; resolve it against its spec first")
    h = spec.horizon
    n_rows = window.shape[0]
    start = max(c.warmup(spec) for c in candidates)
    n = n_rows - h - start
    nothing = np.full(len(candidates), np.nan)
    if n < 2:
        return nothing
    try:
        splits = cv_splits(n, search, h)
    except StatsInputError:
        return nothing
    y = training_targets(window, spec)
    fold_loss = np.full((len(candidates), len(splits)), np.nan)
    for k, (train_pos, test_pos) in enumerate(splits):
        train = np.zeros(n_rows, dtype=np.bool_)
        train[start + train_pos] = True
        test = np.zeros(n_rows, dtype=np.bool_)
        test[start + test_pos] = True
        y_test = y[test]
        common = np.isfinite(y_test)
        if search.score == "qlike":
            common &= np.where(common, y_test, 1.0) > 0.0
        forecasts: list[FloatArray | None] = []
        for c, model in enumerate(candidates):
            state = model.fit_rows(window, spec, fold_seed(seed, c, k), train)
            f = _fold_forecast(model, window, spec, state, test)
            have = np.isfinite(f)
            if bool(have.any()):
                common &= have
                forecasts.append(f)
            else:
                forecasts.append(None)
        if not bool(common.any()):
            continue
        for c, f in enumerate(forecasts):
            if f is not None:
                cells = scoring.cell_losses(search.score, y_test[common], f[common])
                fold_loss[c, k] = float(cells.mean())
    # A candidate needs a loss in every fold: one that failed somewhere is not comparable.
    return np.where(np.isfinite(fold_loss).all(axis=1), fold_loss.sum(axis=1), np.nan) / len(splits)


def choose(losses: FloatArray) -> int:
    """Index of the lowest finite loss; the first one on ties; 0 when none is finite."""
    finite = np.isfinite(losses)
    if not bool(finite.any()):
        return 0
    return int(np.argmin(np.where(finite, losses, np.inf)))


@dataclass(frozen=True)
class TunedState:
    """What a tuned fit produced: the chosen candidate, the evidence and its state."""

    chosen: int
    cv_loss: FloatArray  # [C] mean cross-validation loss per candidate (NaN: none)
    state: Any


class TunedForecaster(Forecaster):
    """One model whose hyperparameters are chosen inside each training window.

    ``candidates[i]`` is the model built with ``configs[i]`` on top of its fixed
    parameters, in the canonical grid order of ``search.candidates()``.
    """

    name: ClassVar[str] = "tuned"
    supported_targets: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        candidates: tuple[WindowForecaster, ...],
        configs: tuple[dict[str, ParamValue], ...],
        search: SearchSpec,
    ) -> None:
        if not candidates or len(candidates) != len(configs):
            raise SpecError("a tuned model needs one configuration per candidate")
        if len(candidates) > search.max_candidates:
            raise SpecError(
                f"{len(candidates)} candidates exceed the budget of {search.max_candidates}"
            )
        self.candidates = candidates
        self.configs = configs
        self.search = search
        base = candidates[0]
        # Class-level declarations of the wrapped model, carried on the instance: the
        # driver reads them from the forecaster it is given. A tuned model is never a
        # baseline (the spec refuses a search on the benchmark).
        for attr, value in (
            ("name", base.name),
            ("description", f"{base.description} (tuned)"),
            ("supported_targets", base.supported_targets),
            ("nests", base.nests),
            ("is_baseline", False),
        ):
            setattr(self, attr, value)

    def resolved(self, spec: ForecastSpec) -> SearchSpec:
        """The search with its defaults filled in from ``spec``."""
        return resolve_search(
            self.search, target=spec.target, horizon=spec.horizon, scoring=tuple(spec.scoring)
        )

    def min_history(self, spec: ForecastSpec) -> int:
        return max(c.min_history(spec) for c in self.candidates)

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> TunedState:
        window = training_window(view, spec)
        losses = cv_losses(self.candidates, window, spec, self.resolved(spec), seed)
        chosen = choose(losses)
        return TunedState(chosen, losses, self.candidates[chosen].fit(view, spec, seed))

    def predict(self, view: PITView, state: TunedState) -> FloatArray:
        return self.candidates[state.chosen].predict(view, state.state)


@dataclass
class TuningRecord:
    """What a tuned model chose at each refit of one run, and on what evidence."""

    configs: tuple[dict[str, ParamValue], ...]  # candidate index -> configuration
    cv: str
    folds: int
    embargo: int | None
    score: str
    chosen: NDArray[np.int64]  # [n_refits] candidate index used after each refit
    cv_loss: FloatArray  # [n_refits, C] mean cross-validation loss (NaN: none)

    @property
    def n_candidates(self) -> int:
        return len(self.configs)

    @property
    def unranked_refits(self) -> int:
        """Refits at which no candidate had a cross-validation loss."""
        if self.cv_loss.shape[0] == 0:
            return 0
        return int((~np.isfinite(self.cv_loss).any(axis=1)).sum())

    @property
    def n_distinct_chosen(self) -> int:
        return len(np.unique(self.chosen))

    @property
    def modal_config(self) -> int:
        """The candidate chosen most often (the earliest in grid order on ties)."""
        return int(np.bincount(self.chosen, minlength=self.n_candidates).argmax())

    @property
    def modal_share(self) -> float:
        """Share of refits won by the modal configuration."""
        if len(self.chosen) == 0:
            return float("nan")
        return float((self.chosen == self.modal_config).mean())

    def chosen_configs(self) -> list[dict[str, ParamValue]]:
        return [dict(self.configs[int(i)]) for i in self.chosen]

    def scheme(self) -> str:
        if self.cv == "purged_kfold":
            return f"purged {self.folds}-fold, embargo {self.embargo}, score {self.score}"
        return f"nested walk-forward with {self.folds} folds, score {self.score}"

    def labels(self, model: str) -> list[str]:
        out = [
            f"{model}: tuned over {self.n_candidates} configurations inside each training "
            f"window ({self.scheme()}); counted as one model"
        ]
        if self.unranked_refits:
            out.append(
                f"{model}: cross-validation could not rank the configurations at "
                f"{self.unranked_refits} of {len(self.chosen)} refits (too little training "
                "data); the first configuration of the grid was used there"
            )
        return out

    def summary(self, model: str) -> dict[str, float]:
        base = f"{model}.tuning"
        return {
            f"{base}.n_candidates": float(self.n_candidates),
            f"{base}.n_distinct_chosen": float(self.n_distinct_chosen),
            f"{base}.modal_share": self.modal_share,
            f"{base}.unranked_refits": float(self.unranked_refits),
        }

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form (NaN losses are written as ``null``)."""
        return {
            "configs": [dict(c) for c in self.configs],
            "cv": self.cv,
            "folds": self.folds,
            "embargo": self.embargo,
            "score": self.score,
            "chosen": [int(i) for i in self.chosen],
            "cv_loss": [
                [float(x) if np.isfinite(x) else None for x in row] for row in self.cv_loss
            ],
        }

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> TuningRecord:
        configs = tuple(dict(c) for c in doc["configs"])
        loss = np.array(
            [[np.nan if x is None else float(x) for x in row] for row in doc["cv_loss"]],
            dtype=np.float64,
        ).reshape(len(doc["cv_loss"]), len(configs))
        return cls(
            configs=configs,
            cv=str(doc["cv"]),
            folds=int(doc["folds"]),
            embargo=None if doc["embargo"] is None else int(doc["embargo"]),
            score=str(doc["score"]),
            chosen=np.array(doc["chosen"], dtype=np.int64),
            cv_loss=loss,
        )

    @classmethod
    def collect(
        cls, model: TunedForecaster, spec: ForecastSpec, states: list[TunedState]
    ) -> TuningRecord:
        search = model.resolved(spec)
        assert search.score is not None
        return cls(
            configs=model.configs,
            cv=search.cv,
            folds=search.folds,
            embargo=search.embargo,
            score=search.score,
            chosen=np.array([s.chosen for s in states], dtype=np.int64),
            cv_loss=np.array([s.cv_loss for s in states], dtype=np.float64).reshape(
                len(states), len(model.configs)
            ),
        )
