# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Custom forecasting models in the sandbox (interface ``model/v1``): conformance at both
isolation levels, the rejections it must make, state that never leaves the sandbox,
time that only moves forward in a child, registration, and use in recorded forecast runs
through the CLI and the tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from researchkit import garch, make_ctx
from typer.testing import CliRunner

from quantlab.data.pit import synthetic_panel
from quantlab.domain.errors import SpecError
from quantlab.domain.forecast import ForecastSpec, ModelRef
from quantlab.models import registry as model_registry
from quantlab.research.context import ResearchContext
from quantlab.research.forecast_runner import run_forecast_trial
from quantlab.research.ledger import Ledger
from quantlab.sandbox import model_store
from quantlab.sandbox.errors import SandboxContractError
from quantlab.sandbox.model_conformance import run_model_conformance
from quantlab.sandbox.models import ModelSession, make_spec_view
from quantlab.sandbox.registry import (
    open_custom_model,
    register_custom_model,
    usable_model_record,
)
from quantlab.sandbox.runner import SandboxSession
from quantlab.sandbox.settings import SandboxSettings
from quantlab.tools import sandbox_tools
from quantlab.tools.custom import custom_signals
from quantlab.tools.registry import ToolRegistry

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "models" / "shrunk_ewma.py"

MEAN_MODEL = '''
"""Shrunk historical mean of returns."""
import numpy as np

TARGETS = ("return",)
DEFAULTS = {"shrink": 0.5}
MIN_HISTORY = 20


def fit(view, spec, seed):
    r = view.returns(view.index + 1)
    return {"mean": np.nanmean(r, axis=0) * (1.0 - spec["params"]["shrink"]), "h": spec["horizon"]}


def predict(view, state):
    return state["h"] * state["mean"]
'''


def model(
    body_fit: str = "return {}",
    body_predict: str = "return np.zeros(len(view.instruments))",
    head: str = "",
) -> str:
    return (
        f"import numpy as np\n{head}\nTARGETS = ('return',)\n\n"
        f"def fit(view, spec, seed):\n    {body_fit}\n\n"
        f"def predict(view, state):\n    {body_predict}\n"
    )


def failed(report: Any) -> tuple[str, str]:
    assert not report.passed, report.as_dict()
    check = report.failure
    assert check is not None
    return check.name, check.detail


# ------------------------------------------------------------------- conformance


def test_the_example_model_conforms_at_both_levels(settings: SandboxSettings, level: str) -> None:
    report = run_model_conformance(EXAMPLE.read_text(), settings=settings, level=level)  # type: ignore[arg-type]
    assert report.passed, report.as_dict()
    assert report.isolation_level == level
    assert report.targets == ("realised_variance",)
    assert report.defaults == {"lam": 0.94, "shrink": 0.2}
    assert report.min_history == {"realised_variance": 30}
    assert [c.name for c in report.checks] == [
        "static",
        "loads",
        "executes",
        "output_contract",
        "not_all_nan",
        "deterministic",
        "no_lookahead",
        "runtime_budget",
    ]
    assert report.warnings == ()


def test_a_model_for_several_targets_is_checked_on_each(settings: SandboxSettings) -> None:
    source = model(
        "return {'target': spec['target']}",
        "r = view.returns(5)\n    n = r.shape[1]\n"
        "    if state['target'] == 'direction':\n        return np.full(n, 0.5)\n"
        "    if state['target'] == 'realised_variance':\n        return np.full(n, 1e-4)\n"
        "    return np.nan_to_num(r[-1])",
    ).replace("TARGETS = ('return',)", "TARGETS = ('return', 'realised_variance', 'direction')")
    report = run_model_conformance(source, settings=settings, level="reduced")
    assert report.passed, report.as_dict()
    assert report.targets == ("direction", "realised_variance", "return")
    assert report.warnings == ()


REJECTIONS = [
    (
        "no predict",
        "import numpy as np\ndef fit(view, spec, seed):\n    return 1\n",
        "static",
        "predict",
    ),
    (
        "wrong arity",
        model().replace("def fit(view, spec, seed)", "def fit(view, spec)"),
        "static",
        "exactly 3",
    ),
    ("import os", "import os\n" + model(), "static", "os"),
    (
        "wall clock",
        model(body_predict="t = np.datetime64('now')\n    return np.zeros(len(view.instruments))"),
        "static",
        "wall clock",
    ),
    (
        "bad target",
        model().replace("TARGETS = ('return',)", "TARGETS = ('price',)"),
        "loads",
        "TARGETS",
    ),
    ("huge history", model(head="MIN_HISTORY = 10_000_000"), "loads", "min_history"),
    ("fit raises", model("raise ValueError('boom')"), "executes", "boom"),
    ("state not plain data", model("return {'f': (lambda x: x)}"), "executes", "plain data"),
    (
        "a list",
        model(body_predict="return [0.0] * len(view.instruments)"),
        "output_contract",
        "list",
    ),
    (
        "wrong shape",
        model(body_predict="return np.zeros(len(view.instruments) + 1)"),
        "output_contract",
        "shape",
    ),
    (
        "float32",
        model(body_predict="return np.zeros(len(view.instruments), dtype=np.float32)"),
        "output_contract",
        "float32",
    ),
    (
        "infinite",
        model(body_predict="return np.full(len(view.instruments), np.inf)"),
        "output_contract",
        "infinite",
    ),
    (
        "always NaN",
        model(body_predict="return np.full(len(view.instruments), np.nan)"),
        "not_all_nan",
        "never forecasts",
    ),
    (
        "unseeded",
        model(body_predict="return np.random.default_rng().standard_normal(len(view.instruments))"),
        "deterministic",
        "unseeded",
    ),
]


@pytest.mark.parametrize(
    ("label", "source", "check", "text"), REJECTIONS, ids=[r[0] for r in REJECTIONS]
)
def test_conformance_rejects(
    label: str, source: str, check: str, text: str, settings: SandboxSettings
) -> None:
    name, detail = failed(run_model_conformance(source, settings=settings, level="reduced"))
    assert name == check, (label, detail)
    assert text in detail, (label, detail)


@pytest.mark.parametrize(
    ("target", "value", "text"),
    [("realised_variance", "-1e-4", "strictly positive"), ("direction", "1.5", "[0, 1]")],
)
def test_out_of_range_forecasts_are_rejected(
    target: str, value: str, text: str, settings: SandboxSettings
) -> None:
    source = model(body_predict=f"return np.full(len(view.instruments), {value})").replace(
        "TARGETS = ('return',)", f"TARGETS = ('{target}',)"
    )
    name, detail = failed(run_model_conformance(source, settings=settings, level="reduced"))
    assert name == "output_contract"
    assert text in detail


def test_seeded_randomness_is_accepted(settings: SandboxSettings) -> None:
    source = model(
        "return {'rng': int(np.random.default_rng(seed).integers(1_000_000))}",
        "return np.full(len(view.instruments), state['rng'] * 1e-9)",
    )
    report = run_model_conformance(source, settings=settings, level="reduced")
    assert report.passed, report.as_dict()


def test_a_model_that_ignores_the_data_passes_with_a_warning(settings: SandboxSettings) -> None:
    report = run_model_conformance(model(), settings=settings, level="reduced")
    assert report.passed, report.as_dict()
    assert any("ignores the data" in w for w in report.warnings)


def test_runaway_code_is_stopped_by_the_budget(settings: SandboxSettings) -> None:
    source = model(body_predict="while True:\n        pass")
    report = run_model_conformance(source, settings=settings, level="reduced", budget_seconds=4)
    name, _ = failed(report)
    assert name == "runtime_budget"
    assert report.seconds < 30


# ------------------------------------------------------------------- state and time


def test_fitted_state_stays_in_the_sandbox(settings: SandboxSettings) -> None:
    panel = synthetic_panel(0.01 * np.random.default_rng(1).standard_normal((60, 3)))
    spec = make_spec_view("return", 1, params={"shrink": 0.5})
    with ModelSession(MEAN_MODEL, settings=settings, level="reduced") as a:
        handle = a.fit(panel.view(40), spec, seed=1)
        # The host keeps a reference and a digest, nothing it could interpret.
        assert set(vars(handle)) == {"session", "state_id", "digest", "target", "fit_index"}
        assert len(handle.digest) == 64
        out = a.predict(panel.view(41), handle)
        assert out.shape == (3,)
        with (
            ModelSession(MEAN_MODEL, settings=settings, level="reduced") as b,
            pytest.raises(SandboxContractError, match="belong to this sandbox session"),
        ):
            b.predict(panel.view(41), handle)
        # The same fit gives the same digest in a fresh process.
        with ModelSession(MEAN_MODEL, settings=settings, level="reduced") as c:
            assert c.fit(panel.view(40), spec, seed=1).digest == handle.digest


CACHING_SIGNAL = """
import numpy as np
SEEN = {}

def signal(view, params):
    r = view.returns(1)
    SEEN[view.index] = r[-1].copy()
    later = SEEN.get(view.index + 1)
    # Perfect foresight if an earlier pass left tomorrow's return behind.
    return later if later is not None else np.zeros(r.shape[1])
"""


def test_a_second_pass_gets_a_fresh_child_so_nothing_cached_from_later_leaks(
    settings: SandboxSettings, level: str
) -> None:
    panel = synthetic_panel(0.01 * np.random.default_rng(2).standard_normal((30, 3)))
    with SandboxSession(CACHING_SIGNAL, "signal", settings=settings, level=level) as session:  # type: ignore[arg-type]

        def run() -> np.ndarray:
            out = []
            for t in range(panel.n_times):
                reply = session.request(
                    {"op": "call", "meta": _meta(panel.view(t)), "params": {}}, view=panel.view(t)
                )
                out.append(_decode(reply))
            return np.array(out)

        first = run()
        assert session.restarts == 0
        second = run()
        assert session.restarts == 1
    np.testing.assert_array_equal(first, second)
    assert not first.any()  # never saw tomorrow


def _meta(view: Any) -> dict[str, Any]:
    from quantlab.sandbox import protocol

    return protocol.view_meta(view)


def _decode(reply: dict[str, Any]) -> np.ndarray:
    from quantlab.sandbox import protocol

    return protocol.decode_array(reply["array"], max_elements=10_000)


CACHING_MODEL = """
import numpy as np
TARGETS = ("return",)
DEFAULTS = {"tag": 0}
MIN_HISTORY = 2
SEEN = {}

def fit(view, spec, seed):
    return {"h": spec["horizon"]}

def predict(view, state):
    r = view.returns(1)
    SEEN[view.index] = r[-1].copy()
    later = SEEN.get(view.index + 1)
    return later if later is not None else np.zeros(r.shape[1])
"""


def test_two_configurations_of_one_custom_model_cannot_share_the_future(
    tmp_path: Path, settings: SandboxSettings
) -> None:
    ctx = make_ctx(tmp_path)
    record, _ = register_custom_model(
        ctx.conn, "cache", CACHING_MODEL, settings=settings, level="reduced"
    )
    assert record.passed, record.conformance  # each pass alone is honest
    ref = record.reference
    spec = ForecastSpec(
        dataset="memory",
        period={"start": "2000-01-01", "end": "2030-01-01"},  # type: ignore[arg-type]
        target="return",
        models=(
            ModelRef(name="zero"),
            ModelRef(name=ref, label="a", params={"tag": 1}),
            ModelRef(name=ref, label="b", params={"tag": 2}),
        ),
        benchmark="zero",
        scheme={"min_train": 10, "refit_every": 5},  # type: ignore[arg-type]
        mcs_n_boot=100,
    )
    panel = synthetic_panel(0.01 * np.random.default_rng(3).standard_normal((80, 3)))
    from quantlab.engines.forecast.driver import run_forecast_eval
    from quantlab.sandbox.registry import custom_model_factory

    with open_custom_model(ctx.conn, record.code_hash, settings=settings, level="reduced") as s:
        factory = custom_model_factory(record.code_hash, s)
        with model_registry.use_models({ref: factory}):
            res = run_forecast_eval(panel, spec, model_registry.build_all(spec))
        assert s._session.restarts >= 1
    np.testing.assert_array_equal(res.forecasts["a"], res.forecasts["b"])
    assert not res.forecasts["b"].any()


# ------------------------------------------------------------------- registry and runs


def test_registration_is_idempotent_and_a_failure_stays_unusable(
    tmp_path: Path, settings: SandboxSettings
) -> None:
    ctx = make_ctx(tmp_path)
    ok, created = register_custom_model(
        ctx.conn, "m", MEAN_MODEL, settings=settings, level="reduced"
    )
    assert created
    assert ok.passed
    again, created = register_custom_model(
        ctx.conn, "other", MEAN_MODEL, settings=settings, level="reduced"
    )
    assert not created
    assert again.code_hash == ok.code_hash
    assert again.name == "m"
    assert usable_model_record(ctx.conn, ok.code_hash) == ok
    bad, _ = register_custom_model(
        ctx.conn, "bad", model(body_predict="return [0.0]"), settings=settings, level="reduced"
    )
    assert not bad.passed
    with pytest.raises(SpecError, match="failed conformance"):
        usable_model_record(ctx.conn, bad.code_hash)
    with pytest.raises(SpecError, match="no custom model"):
        usable_model_record(ctx.conn, "0" * 64)
    # A model and a signal with the same text have different hashes.
    from quantlab.sandbox import store

    assert model_store.code_hash(MEAN_MODEL) != store.code_hash(MEAN_MODEL)
    with pytest.raises(Exception, match="never deleted"):
        ctx.conn.execute("DELETE FROM custom_model")


def _register(ctx: ResearchContext, settings: SandboxSettings) -> str:
    record, _ = register_custom_model(
        ctx.conn, "shrunk", EXAMPLE.read_text(), settings=settings, level="reduced"
    )
    assert record.passed
    return record.reference


def _spec(ctx: ResearchContext, dataset: str, ref: str, **kw: Any) -> ForecastSpec:
    boundary = ctx.store.holdout_start(dataset).date().isoformat()
    base: dict[str, Any] = {
        "dataset": dataset,
        "period": {"start": "2000-01-01", "end": boundary},
        "target": "realised_variance",
        "horizon": 5,
        "models": [
            {"name": "random_walk"},
            {"name": ref, "label": "shrunk", "params": {"shrink": 0.3}},
        ],
        "benchmark": "random_walk",
        "scheme": {"min_train": 300, "refit_every": 100},
        "mcs_n_boot": 100,
    }
    base.update(kw)
    return ForecastSpec(**base)


def test_a_recorded_forecast_run_uses_the_custom_model_through_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: SandboxSettings
) -> None:
    monkeypatch.setenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", "true")
    ctx = make_ctx(tmp_path)
    ds = garch(ctx, n_days=900)
    ref = _register(ctx, settings)
    spec = _spec(ctx, ds, ref)
    # Without the run context the reference does not resolve: nothing is built in-process.
    with pytest.raises(SpecError, match="must be registered"):
        model_registry.build_all(spec)
    with custom_signals(ctx, spec):
        run = run_forecast_trial(ctx, spec, family="custom")
    c = run.result.comparison("shrunk", "qlike")
    assert np.isfinite(c.mean_loss)
    assert c.skill > 0.2
    row = Ledger(ctx.conn).get(run.trial_id)
    assert ref in row["spec"]  # the code hash is part of the recorded spec
    # Hyperparameters are validated against DEFAULTS; a search is refused.
    bad = _spec(
        ctx, ds, ref, models=[{"name": "random_walk"}, {"name": ref, "params": {"nope": 1}}]
    )
    with custom_signals(ctx, bad), pytest.raises(SpecError, match="no parameters"):
        model_registry.build_all(bad)
    tuned = _spec(
        ctx,
        ds,
        ref,
        models=[{"name": "random_walk"}, {"name": ref, "search": {"grid": {"lam": [0.9, 0.97]}}}],
    )
    with custom_signals(ctx, tuned), pytest.raises(SpecError, match="cannot be tuned"):
        model_registry.build_all(tuned)


def test_cli_registers_lists_and_forecasts_with_a_custom_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab.entrypoints.cli import app

    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", "true")
    runner = CliRunner()
    out = runner.invoke(app, ["model", "register", str(EXAMPLE), "--name", "shrunk"])
    assert out.exit_code == 0, out.output
    ref = next(w for w in out.output.split() if w.startswith("custom:"))
    assert "no_lookahead: passed" in out.output
    listed = runner.invoke(app, ["model", "list"])
    assert ref in listed.output
    assert "passed" in listed.output
    assert (
        runner.invoke(
            app, ["data", "synth", "garch", "--seed", "3", "--params", '{"n_days": 900}']
        ).exit_code
        == 0
    )
    spec = tmp_path / "fc.yaml"
    spec.write_text(
        "dataset: syn_garch\nperiod: {start: '2000-01-01', end: '2002-06-01'}\n"
        "target: realised_variance\nhorizon: 5\nbenchmark: random_walk\n"
        f"models: [{{name: random_walk}}, {{name: '{ref}', label: shrunk}}]\n"
        "scheme: {min_train: 300, refit_every: 100}\nmcs_n_boot: 100\n"
    )
    res = runner.invoke(app, ["forecast", str(spec), "--family", "custom"])
    assert res.exit_code == 0, res.output
    assert "shrunk" in res.output
    bad = tmp_path / "bad.py"
    bad.write_text(model(body_predict="return [0.0]"))
    failed_reg = runner.invoke(app, ["model", "register", str(bad), "--name", "bad"])
    assert failed_reg.exit_code == 1
    assert "conformance FAILED" in failed_reg.output


def test_tools_register_and_list_custom_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", "true")
    reg = ToolRegistry()
    sandbox_tools.register(reg)
    ctx = make_ctx(tmp_path)
    out = reg.call(ctx, "model_register_custom", {"name": "shrunk", "source": EXAMPLE.read_text()})
    assert out["ok"], out
    assert out["usable"] is True
    assert out["targets"] == ["realised_variance"]
    assert out["reference"].startswith("custom:")
    listed = reg.call(ctx, "model_list_custom", {})
    assert [m["reference"] for m in listed["models"]] == [out["reference"]]
    assert "sandbox" in listed


def test_a_forecast_hypothesis_with_a_custom_candidate_runs_its_whole_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: SandboxSettings
) -> None:
    """Power, registration and evaluation with robustness re-runs (each a second pass over
    the period, so each gets a fresh child), all with the code in the sandbox."""
    from researchkit import forecast_experiment, forecast_hypothesis

    from quantlab.domain.verdicts import Verdict
    from quantlab.research.evaluate import estimate_power, evaluate
    from quantlab.research.hypotheses import HypothesisRegistry

    monkeypatch.setenv("QUANTLAB_SANDBOX_ALLOW_REDUCED", "true")
    ctx = make_ctx(tmp_path)
    ds = garch(ctx)
    ref = _register(ctx, settings)
    exp = forecast_experiment(
        ctx, ds, models=[{"name": "random_walk"}, {"name": ref, "label": "shrunk"}]
    )
    spec = forecast_hypothesis(
        ctx,
        ds,
        experiment=exp,
        model="shrunk",
        robustness_plan=("subperiods", "refit_frequency", "window"),
    )
    registry = HypothesisRegistry(ctx.conn, ctx.store)
    hid = registry.draft(spec)
    registry.register(hid, user_confirmed=True)
    with custom_signals(ctx, spec.experiment):
        estimate_power(ctx, spec)
        ev = evaluate(ctx, hid)
    assert ev.verdict is Verdict.PROMISING, (ev.verdict, ev.reasons)
    assert ev.estimate > 0.15
    assert {r["name"] for r in ev.robustness} == {"subperiods", "refit_frequency", "window"}
    assert all(r["passed"] for r in ev.robustness)
