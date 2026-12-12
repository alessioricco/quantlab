# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Walk-forward driver: hand-worked known answers, timing, look-ahead, ledger rule."""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import ValidationError

from quantlab.data.pit import Panel, PITView, synthetic_panel
from quantlab.domain.errors import LedgerError, SpecError
from quantlab.domain.forecast import ForecastSpec
from quantlab.domain.specs import TrialTicket
from quantlab.engines.forecast.driver import (
    clark_west_panel,
    derive_seed,
    required_history,
    run_forecast_eval,
)
from quantlab.engines.forecast.interface import (
    Forecaster,
    ForecastError,
    training_targets,
    training_window,
)
from quantlab.engines.stats.forecast_tests import clark_west, diebold_mariano
from quantlab.models import registry

PERIOD = {"start": "2000-01-01", "end": "2030-01-01"}


def make_spec(**kw: Any) -> ForecastSpec:
    base: dict[str, Any] = {
        "dataset": "memory",
        "period": PERIOD,
        "target": "return",
        "horizon": 1,
        "models": [{"name": "zero"}, {"name": "last"}],
        "benchmark": "zero",
        "scheme": {"min_train": 10, "refit_every": 2},
    }
    base.update(kw)
    return ForecastSpec(**base)


class Const(Forecaster):
    """Constant forecast; stands in for a baseline in these tests."""

    name: ClassVar[str] = "const"
    supported_targets: ClassVar[frozenset[str]] = frozenset(
        {"return", "realised_variance", "direction"}
    )
    is_baseline: ClassVar[bool] = True

    def __init__(self, value: float = 0.0, history: int = 1) -> None:
        self.value, self.history = value, history

    def min_history(self, spec: ForecastSpec) -> int:
        return self.history

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> int:
        return len(view.instruments)

    def predict(self, view: PITView, state: int) -> np.ndarray:
        return np.full(state, self.value)


class Last(Forecaster):
    """Forecasts the latest visible return, and records everything it was shown."""

    name: ClassVar[str] = "last"
    supported_targets: ClassVar[frozenset[str]] = frozenset({"return"})
    nests: ClassVar[tuple[str, ...]] = ()

    def __init__(self) -> None:
        self.fits: list[dict[str, Any]] = []
        self.predicts: list[tuple[int, int, int]] = []

    def min_history(self, spec: ForecastSpec) -> int:
        return 1

    def fit(self, view: PITView, spec: ForecastSpec, seed: int) -> int:
        window = training_window(view, spec)
        labels = training_targets(window, spec)
        known = np.flatnonzero(np.isfinite(labels).all(axis=1))
        first_row = view.index + 1 - window.shape[0]  # panel row of window row 0
        self.fits.append(
            {
                "index": view.index,
                "rows": window.shape[0],
                "all_rows": view.returns(10**9).shape[0],
                # panel row at which the last usable label's target window ends
                "last_label_end": first_row + int(known[-1]) + spec.horizon,
                "seed": seed,
            }
        )
        return len(self.fits)

    def predict(self, view: PITView, state: int) -> np.ndarray:
        self.predicts.append((view.index, view.returns(10**9).shape[0], state))
        return np.array(view.latest("ret"))


def tiny_panel() -> Panel:
    """14 bars, 2 instruments. Rows 0-8 are warm-up (min_train = 10 puts the first
    decision at row 9); rows 9-13 are the ones the arithmetic below uses."""
    ret = np.zeros((14, 2))
    ret[:9, 0] = 0.001
    ret[:9, 1] = -0.001
    ret[9:, 0] = [0.01, 0.02, -0.01, 0.03, 0.01]
    ret[9:, 1] = [0.00, -0.02, 0.02, 0.01, -0.03]
    return synthetic_panel(ret)


# ------------------------------------------------------------------------ known answers


def test_hand_worked_walk_forward() -> None:
    panel = tiny_panel()
    last = Last()
    res = run_forecast_eval(panel, make_spec(), {"zero": Const(0.0), "last": last})

    # Decisions at rows 9..12 (row 13's target is not realised inside the panel).
    np.testing.assert_array_equal(res.decision_index, [9, 10, 11, 12])
    np.testing.assert_array_equal(res.times, panel.times[9:13])
    np.testing.assert_array_equal(res.fit_index, [9, 11])  # refit every 2 decisions
    assert res.models == ("last", "zero")
    assert "warm-up: first 9 bars of the period not evaluated" in res.labels

    # "last" forecasts the return of the decision bar; realised is the next bar's return.
    np.testing.assert_array_equal(
        res.forecasts["last"], [[0.01, 0.00], [0.02, -0.02], [-0.01, 0.02], [0.03, 0.01]]
    )
    np.testing.assert_array_equal(res.forecasts["zero"], np.zeros((4, 2)))
    np.testing.assert_array_equal(
        res.realised, [[0.02, -0.02], [-0.01, 0.02], [0.03, 0.01], [0.01, -0.03]]
    )

    # Squared errors, in units of 1e-4, instrument A then B, averaged across the two:
    #   zero: (4+4)/2=4     (1+4)/2=2.5    (9+1)/2=5     (1+9)/2=5
    #   last: errors A .01 -.03 .04 -.02 -> 1 9 16 4 ; B -.02 .04 -.01 -.04 -> 4 16 1 16
    #         (1+4)/2=2.5   (9+16)/2=12.5  (16+1)/2=8.5  (4+16)/2=10
    mse_zero = np.array([4.0, 2.5, 5.0, 5.0]) * 1e-4
    mse_last = np.array([2.5, 12.5, 8.5, 10.0]) * 1e-4
    np.testing.assert_allclose(res.losses["mse"]["zero"], mse_zero, rtol=1e-12)
    np.testing.assert_allclose(res.losses["mse"]["last"], mse_last, rtol=1e-12)
    # Absolute errors: zero (.02+.02)/2 (.01+.02)/2 (.03+.01)/2 (.01+.03)/2
    #                  last (.01+.02)/2 (.03+.04)/2 (.04+.01)/2 (.02+.04)/2
    np.testing.assert_allclose(res.losses["mae"]["zero"], [0.02, 0.015, 0.02, 0.02], rtol=1e-12)
    np.testing.assert_allclose(res.losses["mae"]["last"], [0.015, 0.035, 0.025, 0.03], rtol=1e-12)

    c = res.comparison("last", "mse")
    assert c.n_periods == 4
    assert c.mean_loss == pytest.approx(8.375e-4)  # (2.5 + 12.5 + 8.5 + 10) / 4
    assert c.benchmark_loss == pytest.approx(4.125e-4)  # (4 + 2.5 + 5 + 5) / 4
    assert c.loss_diff == pytest.approx(4.25e-4)
    assert c.skill == pytest.approx(1 - 8.375 / 4.125)
    # The driver's test is the library's Diebold-Mariano on those two series, horizon 1.
    two = diebold_mariano(mse_last, mse_zero, horizon=1)
    one = diebold_mariano(mse_last, mse_zero, horizon=1, alternative="less")
    assert c.dm_stat == pytest.approx(two.statistic)
    assert c.dm_p == pytest.approx(two.p_value)
    assert c.dm_p_better == pytest.approx(one.p_value)
    assert (c.diff_ci_low, c.diff_ci_high) == pytest.approx((two.ci_low, two.ci_high))
    assert c.dm_stat > 0
    assert c.dm_p_better > 0.5
    # Pooled R2_OS: 1 - (1+9+16+4 + 4+16+1+16) / (4+1+9+1 + 4+4+1+9) = 1 - 67/33.
    assert res.oos_r2 == {"last": pytest.approx(1 - 67 / 33)}
    # Four periods are too few for a model confidence set: reported, not invented.
    assert np.isnan(c.mcs_p)
    assert not c.in_mcs
    assert any("model confidence set not computed" in n for n in c.notes)
    assert np.isnan(c.cw_stat)  # "last" does not declare that it nests the benchmark

    bench = res.comparison("zero", "mse")
    assert bench.skill == pytest.approx(0.0)
    assert np.isnan(bench.dm_stat)
    s = res.summary()
    assert s["last.mse"] == pytest.approx(8.375e-4)
    assert s["last.oos_r2"] == pytest.approx(1 - 67 / 33)
    assert s["n_periods"] == 4
    assert s["n_refits"] == 2
    assert s["last.coverage"] == 1.0
    assert all(isinstance(v, float) for v in s.values())
    assert res.scored_cells == {"mse": 8, "mae": 8}
    assert res.spec_hash == make_spec().spec_hash()

    # The clock: fits at 9 and 11 only; each predict saw exactly rows 0..t and used the
    # state of the latest fit at or before t.
    assert [f["index"] for f in last.fits] == [9, 11]
    assert last.predicts == [(9, 10, 1), (10, 11, 1), (11, 12, 2), (12, 13, 2)]


def test_hand_worked_variance_and_direction_with_horizon_two() -> None:
    panel = tiny_panel()
    # h = 2, decisions at rows 9, 10, 11 (targets end at rows 11, 12, 13).
    # Realised variance (1e-4): A: 4+1=5, 1+9=10, 9+1=10 ; B: 4+4=8, 4+1=5, 1+9=10.
    spec = make_spec(
        target="realised_variance",
        horizon=2,
        models=[{"name": "historical_mean"}, {"name": "ewma"}],
        benchmark="historical_mean",
    )
    res = run_forecast_eval(panel, spec, {"historical_mean": Const(5e-4), "ewma": Const(10e-4)})
    np.testing.assert_array_equal(res.decision_index, [9, 10, 11])
    np.testing.assert_allclose(
        res.realised, np.array([[5, 8], [10, 5], [10, 10]]) * 1e-4, rtol=1e-12
    )
    assert "overlapping 2-bar targets: tests use horizon=2" in res.labels
    # MSE of the constant 5e-4 (1e-8): (0+9)/2, (25+0)/2, (25+25)/2.
    np.testing.assert_allclose(
        res.losses["mse"]["historical_mean"], np.array([4.5, 12.5, 25.0]) * 1e-8, rtol=1e-9
    )
    # QLIKE y/f - log(y/f) - 1 for the constant 10e-4: ratios A .5 1 1 ; B .8 .5 1.
    q = lambda x: x - np.log(x) - 1  # noqa: E731
    np.testing.assert_allclose(
        res.losses["qlike"]["ewma"],
        [(q(0.5) + q(0.8)) / 2, (q(1.0) + q(0.5)) / 2, 0.0],
        rtol=1e-12,
        atol=1e-15,
    )

    # Direction of the 2-bar return: A: 1.02*0.99>1 ->1, 0.99*1.03>1 ->1, 1.03*1.01 ->1
    #                                B: 0.98*1.02<1 ->0, 1.02*1.01 ->1, 1.01*0.97<1 ->0
    spec = make_spec(
        target="direction",
        horizon=2,
        forecast_type="probability",
        models=[{"name": "climatology"}, {"name": "sure"}],
        benchmark="climatology",
    )
    res = run_forecast_eval(panel, spec, {"climatology": Const(0.5), "sure": Const(0.8)})
    np.testing.assert_array_equal(res.realised, [[1, 0], [1, 1], [1, 0]])
    np.testing.assert_allclose(res.losses["brier"]["climatology"], [0.25, 0.25, 0.25])
    # p = 0.8: Brier (0.04 + 0.64)/2 = 0.34, (0.04 + 0.04)/2 = 0.04, 0.34.
    np.testing.assert_allclose(res.losses["brier"]["sure"], [0.34, 0.04, 0.34], rtol=1e-12)
    ll = [-(np.log(0.8) + np.log(0.2)) / 2, -np.log(0.8), -(np.log(0.8) + np.log(0.2)) / 2]
    np.testing.assert_allclose(res.losses["log_loss"]["sure"], ll, rtol=1e-12)
    assert res.oos_r2 == {}


def test_cells_are_scored_only_where_every_model_has_a_forecast() -> None:
    class Gappy(Last):
        def predict(self, view: PITView, state: int) -> np.ndarray:
            out = super().predict(view, state)
            if view.index == 10:
                out[1] = np.nan
            return out

    ret = np.array(tiny_panel().raw("ret"))
    ret[12, 0] = np.nan  # a missing bar: the target of decision 11 for A does not exist
    res = run_forecast_eval(
        synthetic_panel(ret), make_spec(), {"zero": Const(0.0), "last": Gappy()}
    )
    # Realised cells: 8 - 1 = 7. "last" has no forecast at (10, B), and at (12, A) the
    # decision bar itself is missing so the latest return is NaN: 5 of 7 covered.
    assert res.coverage == {"last": pytest.approx(5 / 7), "zero": 1.0}
    assert res.scored_cells["mse"] == 5
    assert any("common sample: 2 of 7 cells dropped" in s for s in res.labels)
    # Decision 10 is scored on A only for both models: zero's loss there is (-0.01)^2.
    assert res.losses["mse"]["zero"][1] == pytest.approx(1e-4)


def test_qlike_drops_zero_realised_variance_cells() -> None:
    ret = np.array(tiny_panel().raw("ret"))
    ret[10:12, 1] = 0.0  # B's 2-bar realised variance at decision 9 is exactly zero
    spec = make_spec(
        target="realised_variance",
        horizon=2,
        models=[{"name": "historical_mean"}, {"name": "ewma"}],
        benchmark="historical_mean",
    )
    res = run_forecast_eval(
        synthetic_panel(ret), spec, {"historical_mean": Const(5e-4), "ewma": Const(1e-3)}
    )
    assert res.scored_cells == {"mse": 6, "qlike": 5}
    assert "qlike: 1 cells with zero realised variance not scored" in res.labels


def test_clark_west_panel_reduces_to_the_ordinary_test_for_one_instrument() -> None:
    rng = np.random.default_rng(5)
    y = rng.normal(0, 1, 200)
    small = np.zeros(200)
    large = 0.2 * rng.normal(0, 1, 200)
    for h in (1, 3):
        ref = clark_west(y, small, large, horizon=h)
        stat, p = clark_west_panel(
            y[:, None], small[:, None], large[:, None], np.ones((200, 1), dtype=bool), h
        )
        assert stat == pytest.approx(ref.statistic, rel=1e-10)
        assert p == pytest.approx(ref.p_value, rel=1e-10)


def test_clark_west_is_reported_when_the_benchmark_is_nested() -> None:
    rng = np.random.default_rng(8)
    panel = synthetic_panel(rng.normal(0, 0.01, (400, 3)))
    spec = make_spec(
        models=[{"name": "zero"}, {"name": "historical_mean"}, {"name": "ar1"}],
        scheme={"min_train": 100, "refit_every": 20},
    )
    res = run_forecast_eval(panel, spec, registry.build_all(spec))
    for model in ("historical_mean", "ar1"):
        c = res.comparison(model, "mse")
        assert np.isfinite(c.cw_stat)
        assert 0.0 <= c.cw_p <= 1.0
        assert any("nested" in n for n in c.notes)
        assert np.isnan(res.comparison(model, "mae").cw_stat)  # Clark-West is an MSPE test
        assert 0.0 <= c.mcs_p <= 1.0
    assert res.summary()["ar1.mse.cw_p"] == res.comparison("ar1", "mse").cw_p


# ------------------------------------------------------------------- timing, look-ahead


@pytest.mark.parametrize("window", ["expanding", "rolling"])
@pytest.mark.parametrize("horizon", [1, 3])
def test_training_never_uses_a_label_that_ends_after_the_fit_time(
    window: str, horizon: int
) -> None:
    rng = np.random.default_rng(1)
    panel = synthetic_panel(rng.normal(0, 0.01, (80, 2)))
    scheme: dict[str, Any] = {"min_train": 20, "refit_every": 7, "window": window}
    if window == "rolling":
        scheme["rolling_size"] = 25
    last = Last()
    spec = make_spec(horizon=horizon, scheme=scheme)
    res = run_forecast_eval(panel, spec, {"zero": Const(0.0), "last": last})
    assert [f["index"] for f in last.fits] == list(res.fit_index)
    assert list(res.fit_index) == list(range(19, 80 - horizon, 7))
    for f in last.fits:
        assert f["all_rows"] == f["index"] + 1  # the view ends at the fit bar
        assert f["rows"] == (min(25, f["index"] + 1) if window == "rolling" else f["index"] + 1)
        # gap = horizon: the last usable label ends exactly at the fit bar, never later
        assert f["last_label_end"] == f["index"]
        assert f["seed"] == derive_seed(spec.seed, "last")
    assert [p[:2] for p in last.predicts] == [(int(t), int(t) + 1) for t in res.decision_index]
    assert spec.scheme.gap == horizon


def test_a_view_exposes_nothing_after_its_decision_time() -> None:
    rng = np.random.default_rng(2)
    ret = rng.normal(0, 0.01, (50, 3))
    panel = synthetic_panel(ret, features={"x": rng.normal(size=(50, 3))})
    t = 20
    view = panel.view(t)
    public = {name for name in dir(view) if not name.startswith("_")}
    assert public == {
        "clock",
        "index",
        "instruments",
        "periods_per_year",
        "has_field",
        "window",
        "latest",
        "returns",
        "prices",
        "members",
    }
    for name in panel.field_names:
        w = view.window(name, 10**9)
        assert w.shape[0] == t + 1  # asking for more history never yields later rows
        np.testing.assert_array_equal(w, panel.raw(name)[: t + 1])
        with pytest.raises(ValueError):
            w[0, 0] = 1.0  # read-only: a model cannot write through to the panel
    np.testing.assert_array_equal(view.returns(1)[-1], ret[t])
    assert view.prices(10**9).shape[0] == t + 1
    for bad in (0, -5):
        with pytest.raises(ValueError):
            view.window("ret", bad)  # no negative lookback trick to reach forward
    with pytest.raises(AttributeError):
        view.t = t + 1  # type: ignore[attr-defined]  # the clock cannot be moved


def test_a_forecaster_that_grabs_the_newest_data_still_cannot_see_the_target() -> None:
    """The greediest model possible through the interface (forecast = the newest return
    it can reach) gets the decision bar's return, not the next bar's."""
    rng = np.random.default_rng(3)
    ret = rng.normal(0, 0.01, (60, 2))
    res = run_forecast_eval(synthetic_panel(ret), make_spec(), {"zero": Const(0.0), "last": Last()})
    idx = res.decision_index
    np.testing.assert_array_equal(res.forecasts["last"], ret[idx])
    np.testing.assert_array_equal(res.realised, ret[idx + 1])
    assert not np.array_equal(res.forecasts["last"], res.realised)


def garch_like(seed: int, t: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ret = np.empty((t, n))
    s2 = np.full(n, 1e-4)
    for i in range(t):
        ret[i] = np.sqrt(s2) * rng.standard_normal(n) + 2e-4
        s2 = 5e-6 + 0.1 * ret[i] ** 2 + 0.85 * s2
    return ret


FAST_PARAMS: dict[str, dict[str, Any]] = {
    "garch11": {"min_obs": 100},
    "har": {"min_obs": 40},
    "gbm": {"max_iter": 15, "min_rows": 80, "min_samples_leaf": 20},
    "gaussian_garch": {"min_obs": 100},
    "fhs_ewma": {"min_obs": 60},
    "historical_quantiles": {"min_obs": 60},
}
PERTURBATION_CASES = [
    ("return", "zero"),
    ("realised_variance", "random_walk"),
    ("direction", "climatology"),
    ("return_quantiles", "historical_quantiles"),
]
FORECAST_TYPE = {"direction": "probability", "return_quantiles": "quantile"}


@pytest.mark.parametrize("window", ["expanding", "rolling"])
@pytest.mark.parametrize(("target", "benchmark"), PERTURBATION_CASES)
def test_perturbation_after_T_changes_nothing_before_T_for_every_builtin_model(
    target: str, benchmark: str, window: str
) -> None:
    """docs/09-testing.md, perturbation test: alter every return after bar T and re-run.
    Forecasts at decision times <= T, and realised targets and losses whose target window
    ends by T, must be bit-identical."""
    t_all, cut, h = 330, 250, 2
    ret = garch_like(11, t_all, 3)
    other = ret.copy()
    other[cut + 1 :] = garch_like(99, t_all - cut - 1, 3) * 3.0
    names = [m["id"] for m in registry.list_models() if target in m["supported_targets"]]
    scheme: dict[str, Any] = {"min_train": 110, "refit_every": 30, "window": window}
    if window == "rolling":
        scheme["rolling_size"] = 150
    spec = make_spec(
        target=target,
        horizon=h,
        models=[{"name": m, "params": FAST_PARAMS.get(m, {})} for m in names],
        benchmark=benchmark,
        scheme=scheme,
        forecast_type=FORECAST_TYPE.get(target, "point"),
        mcs_n_boot=100,
    )
    a = run_forecast_eval(synthetic_panel(ret), spec, registry.build_all(spec))
    b = run_forecast_eval(synthetic_panel(other), spec, registry.build_all(spec))
    np.testing.assert_array_equal(a.decision_index, b.decision_index)
    np.testing.assert_array_equal(a.fit_index, b.fit_index)
    idx = a.decision_index
    seen = idx <= cut  # inputs fully before T
    known = idx + h <= cut  # target fully before T
    assert seen.sum() > 100
    assert (~seen).sum() > 50
    assert (a.fit_index > cut).any()  # at least one refit after the cut
    np.testing.assert_array_equal(a.realised[known], b.realised[known])
    assert not np.array_equal(a.realised[~known], b.realised[~known])
    for model in names:
        fa, fb = a.forecasts[model], b.forecasts[model]
        assert np.isfinite(fa).all(), model  # every model actually forecasts
        np.testing.assert_array_equal(fa[seen], fb[seen], err_msg=model)
        for score in spec.scoring:
            np.testing.assert_array_equal(
                a.losses[score][model][known], b.losses[score][model][known], err_msg=model
            )
            assert not np.array_equal(
                a.losses[score][model][~known], b.losses[score][model][~known]
            )
        if model != "zero":  # the test has teeth: later forecasts do react to the change
            assert not np.array_equal(fa[~seen], fb[~seen]), model


def test_perturbation_cases_cover_every_registered_model() -> None:
    targets = {target for target, _ in PERTURBATION_CASES}
    covered = {m["id"] for m in registry.list_models() if targets & set(m["supported_targets"])}
    assert covered == set(registry.MODELS)


# ---------------------------------------------------------- ledger rule and determinism


def test_real_data_cannot_be_evaluated_without_a_recorded_trial() -> None:
    real = dataclasses.replace(tiny_panel(), synthetic=False)
    models: dict[str, Forecaster] = {"zero": Const(0.0), "last": Last()}
    with pytest.raises(LedgerError, match="without a trial-ledger entry"):
        run_forecast_eval(real, make_spec(), models)
    with pytest.raises(LedgerError):
        run_forecast_eval(real, make_spec(), models, ticket=TrialTicket(spec_hash="x"))
    res = run_forecast_eval(real, make_spec(), models, ticket=TrialTicket(trial_id=7))
    assert not res.synthetic


def test_deterministic_and_independent_of_forecaster_dict_order() -> None:
    panel = synthetic_panel(garch_like(4, 260, 2))
    names = ["random_walk", "ewma", "gbm", "har"]
    spec = make_spec(
        target="realised_variance",
        models=[{"name": m, "params": FAST_PARAMS.get(m, {})} for m in names],
        benchmark="random_walk",
        scheme={"min_train": 110, "refit_every": 50},
        mcs_n_boot=200,
        seed=3,
    )
    built = registry.build_all(spec)
    a = run_forecast_eval(panel, spec, built)
    b = run_forecast_eval(panel, spec, registry.build_all(spec))
    c = run_forecast_eval(panel, spec, {k: built[k] for k in reversed(list(built))})
    for other in (b, c):
        assert other.models == a.models == tuple(sorted(names))
        for m in names:
            np.testing.assert_array_equal(a.forecasts[m], other.forecasts[m])
        assert repr(a.comparisons) == repr(other.comparisons)
        assert repr(a.summary()) == repr(other.summary())
    # The seed is an input: the bootstrap p-values and the seeded model depend on it.
    d = run_forecast_eval(panel, spec.model_copy(update={"seed": 4}), registry.build_all(spec))
    np.testing.assert_array_equal(a.forecasts["ewma"], d.forecasts["ewma"])
    assert a.spec_hash != d.spec_hash
    assert 0 <= a.comparison("gbm", "qlike").mcs_p <= 1


# --------------------------------------------------------------------------- validation


def test_spec_defaults_and_hash() -> None:
    spec = make_spec(horizon=3)
    assert spec.kind == "forecast"
    assert spec.scoring == ("mse", "mae")
    assert spec.scheme.gap == 3
    explicit = make_spec(horizon=3, scheme={"min_train": 10, "refit_every": 2, "gap": 3})
    assert explicit.spec_hash() == spec.spec_hash()
    assert make_spec(horizon=2).spec_hash() != spec.spec_hash()
    assert make_spec(
        target="realised_variance", benchmark="ewma", models=[{"name": "ewma"}]
    ).scoring == ("mse", "qlike")
    two = make_spec(
        models=[{"name": "zero"}, {"name": "gbm"}, {"name": "gbm", "label": "gbm_deep"}]
    )
    assert two.model_keys == ("zero", "gbm", "gbm_deep")
    assert ForecastSpec.model_validate_json(spec.model_dump_json()) == spec


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"benchmark": "last"}, "is not a baseline"),
        ({"models": [{"name": "gbm"}], "benchmark": "gbm"}, "is not a baseline"),
        ({"benchmark": "ewma"}, "is not one of the models"),
        (
            {"models": [{"name": "random_walk"}], "benchmark": "random_walk"},
            "not a benchmark for target 'return'",
        ),
        ({"scoring": ["qlike"]}, "not proper for target"),
        ({"scoring": ["mse", "mse"]}, "unique"),
        ({"forecast_type": "probability"}, "forecast_type"),
        ({"target": "direction", "benchmark": "zero"}, "not a benchmark for target"),
        ({"horizon": 0}, "greater than or equal to 1"),
        ({"horizon": 5, "scheme": {"gap": 1}}, "gap must equal the horizon"),
        ({"scheme": {"window": "rolling"}}, "needs rolling_size"),
        ({"scheme": {"window": "rolling", "rolling_size": 100}}, "at least min_train"),
        ({"scheme": {"rolling_size": 300}}, "only meaningful"),
        ({"scheme": {"refit_every": 0}}, "greater than or equal to 1"),
        ({"models": [{"name": "zero"}, {"name": "zero"}]}, "unique"),
        ({"models": []}, "at least 1"),
        ({"target": "volatility"}, "Input should be"),
        ({"forecast_type": "quantiles"}, "Input should be"),
        ({"leak": True}, "Extra inputs"),
    ],
)
def test_spec_validation_errors(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        make_spec(**change)


def test_driver_rejects_inconsistent_inputs() -> None:
    panel = tiny_panel()
    zero, last = Const(0.0), Last()
    with pytest.raises(SpecError, match="do not match"):
        run_forecast_eval(panel, make_spec(), {"zero": zero})
    with pytest.raises(SpecError, match="dataset"):
        run_forecast_eval(panel, make_spec(dataset="other"), {"zero": zero, "last": last})
    with pytest.raises(SpecError, match="not a baseline"):
        run_forecast_eval(panel, make_spec(), {"zero": Last(), "last": last})
    with pytest.raises(SpecError, match="does not forecast"):
        run_forecast_eval(
            panel,
            make_spec(
                target="realised_variance",
                models=[{"name": "ewma"}, {"name": "last"}],
                benchmark="ewma",
            ),
            {"ewma": Const(1e-4), "last": last},
        )
    with pytest.raises(SpecError, match="no decision time can be evaluated"):
        run_forecast_eval(panel, make_spec(), {"zero": Const(0.0, history=14), "last": last})
    assert required_history(make_spec(), {"zero": Const(0.0, history=14), "last": last}) == 14

    class Bad(Const):
        def __init__(self, out: Any) -> None:
            super().__init__()
            self.out = out

        def predict(self, view: PITView, state: int) -> np.ndarray:
            return np.asarray(self.out, dtype=float)

    with pytest.raises(ForecastError, match="shape"):
        run_forecast_eval(panel, make_spec(), {"zero": zero, "last": Bad([0.0])})
    with pytest.raises(ForecastError, match="infinite"):
        run_forecast_eval(panel, make_spec(), {"zero": zero, "last": Bad([0.0, np.inf])})
    var = make_spec(
        target="realised_variance",
        models=[{"name": "ewma"}, {"name": "x"}],
        benchmark="ewma",
    )
    with pytest.raises(ForecastError, match="non-positive variance"):
        run_forecast_eval(panel, var, {"ewma": Const(1e-4), "x": Bad([1e-4, 0.0])})
    prob = make_spec(
        target="direction",
        forecast_type="probability",
        models=[{"name": "climatology"}, {"name": "x"}],
        benchmark="climatology",
    )
    with pytest.raises(ForecastError, match="outside"):
        run_forecast_eval(panel, prob, {"climatology": Const(0.5), "x": Bad([0.5, 1.2])})
