# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Factor attribution of a strategy hypothesis: date alignment by hand, a known-answer
regression, the factor dataset's lockbox, problems reported instead of raised, and the
rule that attribution never touches the verdict."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError
from researchkit import forecast_hypothesis, garch, hypothesis, make_ctx, planted

from quantlab.data import pit, schemas
from quantlab.data.adapters import french
from quantlab.data.store import DataStore
from quantlab.domain.hypothesis import AttributionSpec
from quantlab.engines.stats import hac
from quantlab.research import attribution as attribution_mod
from quantlab.research.attribution import align, bar_dates, factor_attribution
from quantlab.research.context import ResearchContext
from quantlab.research.evaluate import evaluate
from quantlab.research.hypotheses import HypothesisRegistry
from quantlab.research.report import render_report

US = 86_400_000_000


def us(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1_000_000)


def day_number(y: int, m: int, d: int) -> int:
    return us(y, m, d) // US


def write_factors(
    store: DataStore,
    dataset_id: str,
    days: np.ndarray,
    values: dict[str, np.ndarray],
    *,
    lag_days: int = 62,
) -> None:
    """A factor dataset: one value per series per day, at 21:00 UTC, knowable ``lag_days``
    later (the French adapter's rule is about two months)."""
    ev = days.astype("datetime64[D]").astype("datetime64[us]").astype(np.int64) + 21 * 3_600_000_000
    kn = ev + lag_days * US
    frames = [
        pl.DataFrame(
            {
                "series_id": [name] * len(ev),
                "event_time": pl.Series(ev).cast(pl.Datetime("us")).dt.replace_time_zone("UTC"),
                "value": np.asarray(v, dtype=np.float64),
                "knowledge_time": pl.Series(kn).cast(pl.Datetime("us")).dt.replace_time_zone("UTC"),
            }
        )
        for name, v in values.items()
    ]
    macro = pl.concat(frames).cast(schemas.MACRO).sort(schemas.SORT_KEYS["macro"])  # type: ignore[arg-type]
    store.write_snapshot(french.make_card(dataset_id, "daily"), {"macro": macro}, adapter="test")


def business_days(start: str, end: str) -> np.ndarray:
    return np.arange(np.datetime64(start), np.datetime64(end), dtype="datetime64[D]")[
        np.is_busday(np.arange(np.datetime64(start), np.datetime64(end), dtype="datetime64[D]"))
    ]


# --------------------------------------------------------------------------- alignment


def test_bar_dates_put_a_midnight_close_on_the_day_before() -> None:
    times = np.array([us(2024, 1, 5, 21), us(2024, 1, 6, 0), us(2024, 1, 6, 0) + 1])
    assert list(bar_dates(times)) == [
        day_number(2024, 1, 5),
        day_number(2024, 1, 5),
        day_number(2024, 1, 6),
    ]


def test_us_daily_bars_match_their_own_day_one_to_one() -> None:
    fdays = np.array([day_number(2024, 1, d) for d in (2, 3, 4, 5, 8)], dtype=np.int64)
    times = np.array([us(2024, 1, d, 21) for d in (2, 3, 4, 5, 8)])
    r = np.array([0.01, -0.02, 0.03, 0.0, 0.005])
    pos, y, used, empty = align(times, r, fdays)
    assert list(pos) == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(y, r, rtol=0, atol=1e-15)
    assert used.all()
    assert empty == 0


def test_weekend_returns_of_a_seven_day_venue_are_compounded_into_monday() -> None:
    # Factor days Fri 5 and Mon 8 January 2024. Crypto bars end at 00:00 UTC each day.
    fdays = np.array([day_number(2024, 1, 5), day_number(2024, 1, 8)], dtype=np.int64)
    ends = [us(2024, 1, d) for d in (5, 6, 7, 8, 9, 10)]  # cover 4th .. 9th
    r = np.array([0.5, 0.01, 0.02, 0.03, 0.04, 0.9])
    pos, y, used, empty = align(np.array(ends), r, fdays)
    # Bar ending 5 Jan 00:00 is 4 January: before the first factor day, left out.
    # Friday the 5th: the bar ending on the 6th. Monday the 8th: bars covering 6, 7 and 8.
    # The bar covering the 9th lies after the last factor day, left out.
    assert list(pos) == [0, 1]
    assert y[0] == pytest.approx(0.01)
    assert y[1] == pytest.approx(1.02 * 1.03 * 1.04 - 1.0)
    assert list(used) == [False, True, True, True, True, False]
    assert empty == 0


def test_daily_bars_compound_into_a_monthly_factor_and_gaps_are_counted() -> None:
    fdays = np.array(
        [
            day_number(2023, 12, 31),
            day_number(2024, 1, 31),
            day_number(2024, 2, 29),
            day_number(2024, 3, 31),
        ],
        dtype=np.int64,
    )
    times = np.array([us(2024, 1, 10, 21), us(2024, 1, 31, 21), us(2024, 3, 5, 21)])
    r = np.array([0.1, 0.1, 0.2])
    pos, y, _, empty = align(times, r, fdays)
    assert list(pos) == [1, 3]
    assert y == pytest.approx([0.21, 0.2])
    assert empty == 1  # February had no strategy bar


def test_non_finite_strategy_returns_are_left_out() -> None:
    fdays = np.array([day_number(2024, 1, 2), day_number(2024, 1, 3)], dtype=np.int64)
    times = np.array([us(2024, 1, 2, 21), us(2024, 1, 3, 21)])
    pos, _, used, _ = align(times, np.array([np.nan, 0.01]), fdays)
    assert list(pos) == [1]
    assert list(used) == [False, True]


# --------------------------------------------------------------------------- regression


def test_known_loadings_are_recovered_and_match_a_direct_hac_regression(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    days = business_days("2001-01-01", "2012-01-01")
    rng = np.random.default_rng(5)
    f = {"MKT_RF": rng.normal(3e-4, 0.01, days.size), "HML": rng.normal(0, 0.006, days.size)}
    write_factors(ctx.store, "ff", days, f)
    times = days.astype("datetime64[us]").astype(np.int64) + 21 * 3_600_000_000
    alpha_daily = 2e-4
    net = alpha_daily + 0.8 * f["MKT_RF"] - 0.5 * f["HML"] + rng.normal(0, 0.002, days.size)
    a = factor_attribution(
        ctx, AttributionSpec(dataset="ff", factors=("MKT_RF", "HML")), times, net
    )
    assert a.problem is None
    assert a.betas["MKT_RF"] == pytest.approx(0.8, abs=0.02)
    assert a.betas["HML"] == pytest.approx(-0.5, abs=0.03)
    assert a.alpha_ann == pytest.approx(alpha_daily * 252, abs=0.02)
    assert a.alpha_t_hac > 3
    assert a.r2 > 0.9
    # The same numbers as a direct regression on the rows that were visible.
    n = a.n_periods
    direct = hac.hac_ols(net[:n], np.column_stack([f["MKT_RF"][:n], f["HML"][:n]]))
    assert a.betas["MKT_RF"] == pytest.approx(float(direct.params[1]), rel=1e-12)
    assert a.alpha_t_hac == pytest.approx(float(direct.tvalues[0]), rel=1e-12)
    assert a.alpha_ann == pytest.approx(float(direct.params[0]) * 252, rel=1e-12)


def test_the_factor_lockbox_is_respected_and_the_cut_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(tmp_path)
    days = business_days("2001-01-01", "2008-01-01")
    rng = np.random.default_rng(1)
    write_factors(ctx.store, "ff", days, {"MKT_RF": rng.normal(0, 0.01, days.size)})
    boundary = ctx.store.holdout_start("ff")
    clocks: list[datetime] = []
    real = pit.macro_asof

    def spy(store: Any, dataset: str, clock: pit.Clock, **kw: Any) -> pl.DataFrame:
        clocks.append(clock.now)
        assert "scope" not in kw  # exploration scope, the default
        return real(store, dataset, clock, **kw)

    monkeypatch.setattr(attribution_mod, "macro_asof", spy)
    times = days.astype("datetime64[us]").astype(np.int64) + 21 * 3_600_000_000
    net = rng.normal(0, 0.01, days.size)
    a = factor_attribution(ctx, AttributionSpec(dataset="ff", factors=("MKT_RF",)), times, net)
    assert clocks == [boundary - timedelta(microseconds=1)]
    assert a.problem is None
    assert a.last_date is not None
    last = datetime.fromisoformat(a.last_date).replace(tzinfo=UTC)
    # Nothing at or after the boundary, nor anything not yet knowable just before it.
    assert last + timedelta(days=62, hours=21) < boundary
    assert 0.5 < a.coverage < 0.9
    assert any("covers" in label for label in a.labels)
    assert any("assumed" in label for label in a.labels)


@pytest.mark.parametrize(
    ("factors", "match"),
    [(("MKT_RF", "XYZ"), "no series"), (("MKT_RF",), None)],
)
def test_problems_are_reported_not_raised(
    tmp_path: Path, factors: tuple[str, ...], match: str | None
) -> None:
    ctx = make_ctx(tmp_path)
    days = business_days("2001-01-01", "2012-01-01")
    rng = np.random.default_rng(2)
    write_factors(ctx.store, "ff", days, {"MKT_RF": rng.normal(0, 0.01, days.size)})
    times = days[:40].astype("datetime64[us]").astype(np.int64) + 21 * 3_600_000_000
    a = factor_attribution(
        ctx, AttributionSpec(dataset="ff", factors=factors), times, rng.normal(0, 0.01, 40)
    )
    assert a.problem is not None
    assert (match or "only 40 factor periods") in a.problem
    assert np.isnan(a.alpha_ann)
    assert a.betas == {}
    unknown = factor_attribution(
        ctx, AttributionSpec(dataset="nope", factors=("MKT_RF",)), times, np.zeros(40)
    )
    assert unknown.problem is not None
    assert "not available" in unknown.problem


def test_factor_data_finer_than_the_strategy_bars_is_refused(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    days = business_days("2001-01-01", "2012-01-01")
    rng = np.random.default_rng(3)
    write_factors(ctx.store, "ff", days, {"MKT_RF": rng.normal(0, 0.01, days.size)})
    weekly = days[::5][:200]
    times = weekly.astype("datetime64[us]").astype(np.int64) + 21 * 3_600_000_000
    a = factor_attribution(
        ctx, AttributionSpec(dataset="ff", factors=("MKT_RF",)), times, rng.normal(0, 0.01, 200)
    )
    assert a.problem is not None
    assert "finer" in a.problem


# --------------------------------------------------------------------------- the spec


def test_attribution_spec_rules_and_hashes(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, n_days=400, n_assets=10)
    plain = hypothesis(ctx, ds)
    with_attr = hypothesis(ctx, ds, attribution={"dataset": "ff", "factors": ["MKT_RF", "SMB5"]})
    assert "attribution" not in plain.model_dump()
    assert with_attr.spec_hash() != plain.spec_hash()
    assert with_attr.experiment_hash() == plain.experiment_hash()
    with pytest.raises(ValidationError, match="twice"):
        AttributionSpec(dataset="ff", factors=("HML", "HML"))
    with pytest.raises(ValidationError, match="risk-free"):
        AttributionSpec(dataset="ff", factors=("MKT_RF", "RF"))
    with pytest.raises(ValidationError):
        AttributionSpec(dataset="ff", factors=())
    g = garch(ctx)
    with pytest.raises(ValidationError, match="strategy hypotheses"):
        forecast_hypothesis(ctx, g, attribution={"dataset": "ff", "factors": ["MKT_RF"]})


# --------------------------------------------------------------------------- end to end


def _evaluate(tmp_path: Path, attribution: dict[str, Any] | None) -> tuple[ResearchContext, str]:
    ctx = make_ctx(tmp_path)
    ds = planted(ctx, ic=0.05)
    days = business_days("1999-06-01", "2011-01-01")
    rng = np.random.default_rng(9)
    write_factors(
        ctx.store,
        "ff",
        days,
        {"MKT_RF": rng.normal(3e-4, 0.01, days.size), "HML": rng.normal(0, 0.006, days.size)},
    )
    kw: dict[str, Any] = {} if attribution is None else {"attribution": attribution}
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(hypothesis(ctx, ds, **kw))
    registry.register(hid, user_confirmed=True)
    evaluate(ctx, hid)
    return ctx, hid


def test_attribution_is_reported_and_changes_nothing_else(tmp_path: Path) -> None:
    ctx, hid = _evaluate(tmp_path / "a", {"dataset": "ff", "factors": ["MKT_RF", "HML"]})
    ctx0, hid0 = _evaluate(tmp_path / "b", None)
    with_attr = HypothesisRegistry(ctx.conn, ctx.store).get(hid).evaluation
    without = HypothesisRegistry(ctx0.conn, ctx0.store).get(hid0).evaluation
    assert with_attr is not None
    assert without is not None
    a = with_attr.pop("attribution")
    assert without.pop("attribution") is None
    # Everything that decides or describes the verdict is identical.
    assert with_attr == without
    assert a["problem"] is None
    assert a["coverage"] == pytest.approx(1.0)
    assert set(a["betas"]) == {"MKT_RF", "HML"}
    # The factors are noise unrelated to the strategy: no exposure to speak of.
    assert all(abs(t) < 4 for t in a["beta_t_hac"].values())
    report = render_report(ctx, hid)
    assert "Factor attribution on `ff`" in report
    assert "not used for the verdict" in report
    assert "Beta on MKT_RF" in report
    assert "Factor attribution" not in render_report(ctx0, hid0)
