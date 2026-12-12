# Working notes

Things learned while building that are not obvious from the code. Update when they change.

## Environment

- On the first build machine `uv` was an x86 binary under Rosetta and picked an x86 Python, which makes polars warn about missing CPU features. Force a native interpreter: `UV_PYTHON=cpython-3.13-macos-aarch64-none`.
- In a sandbox where `~/.cache/uv` is not writable, set `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` to project-local directories (`.uv-cache`, `.uv-python`, both git-ignored) and `UV_NO_SYNC=1` after syncing so `uv run` does not try to rebuild the package offline. Editing `pyproject.toml` forces a re-sync that needs network.
- `QUANTLAB_HOME` defaults to `~/.quantlab`. The build session used `./.quantlab` (git-ignored); it holds the Binance and Yahoo snapshots and hypotheses H-2026-0001 and H-2026-0002.
- The `mcp` extra installs fine on the native arm64 interpreter (2.3.0). The earlier `cryptography` build failure was the x86 interpreter under Rosetta.
- The command sandbox cannot bind a loopback port, so the MCP HTTP live test fails inside it and passes outside it.
- The Docker daemon was not running during the build: all container-level sandbox tests skipped.

## Conventions

- Test files have unique basenames and test directories have no `__init__.py`. Shared helpers live in `tests/fixtures/` (on `pythonpath`): `toydata.py`, `researchkit.py`.
- Tests that need to read a whole synthetic dataset define a local `AccessScope` subclass. In `src/`, only `research/lockbox.py` may subclass it (a test checks).
- Wall-clock time comes from `quantlab.clock.utc_now()`; `engines`, `research`, `data`, `domain`, `models` may not call `datetime.now` or use unseeded randomness (static test).
- Annualisation is by the dataset's `periods_per_year` (252 business, 365 crypto). Primary metrics and minimum effects are annualised.
- Daily bar `event_time` is the bar end. Synthetic and Yahoo bars use 21:00 UTC; Binance daily bars end at 00:00 UTC.

## Findings from real data

- Binance's 8 February 2018 outage produced four daily bars with a 00:28 close time. Bars are now keyed on their scheduled end; see ADR 0004.
- Yahoo prices are split-adjusted over the full history. The adapter un-adjusts; the split reconciliation check in validation confirms it on ingest.
- H-2026-0001 (crypto cross-sectional momentum): net Sharpe 0.66, 95% CI -0.17 to 1.51, inconclusive; minimum detectable Sharpe about 1.1 on 6.6 years of daily data. Its record shows two trials because a power probe ran against an earlier snapshot before a re-ingest (the probe no longer runs the strategy).
- H-2026-0002 (ETF 12-1 trend versus equal-weight): excess return -4.3% a year, CI -12.3% to +3.8%, all three robustness checks failed, verdict inconclusive because a 2% effect was undetectable (minimum detectable about 10%).
- Neither holdout has been spent. That decision belongs to the user.

## Things a test caught during the build

- The survivorship world first paid nothing on delisting, which made the "true" mean return negative, not zero. Default recovery is now 1.0.
- Per-period net returns are not individually ordered when a cost rises (the book is slightly more levered after paying costs); the invariant is on final capital.
- Linearity invariants (scaling, sign reversal) hold exactly only on panels without missing bars, because carried positions cannot be resized.
- Run reuse across families let a spec escape a family's trial count; see ADR 0003.

## Statistics library: measured limitations (from the calibration suite)

Each is documented in its module docstring; several are pinned by a test at the size theory predicts.

- **HAC with the default lag rule over-rejects under serial correlation**: about 7% at a nominal 5% for AR(0.3), n=500. The same applies to `sharpe_se(method="lo_hac")` and the Ledoit-Wolf difference test. Prefer `test: stationary_bootstrap` in hypotheses (the studentised bootstrap was within tolerance for i.i.d., AR(0.3), Student-t and GARCH data).
- `lo_iid` Sharpe standard errors are wrong under skewness (12% size), `opdyke` under autocorrelation (14%). Use the method that matches the data, or the bootstrap.
- **Reality check and SPA are mildly liberal under serial dependence** (around 7%). `spa_test` re-studentises inside each resample by default, as `arch` does; Hansen's literal fixed-variance form is `studentize="full_sample"` and over-rejects more.
- The **deflated Sharpe ratio is very conservative** (rejects far below the nominal rate under the null).
- The **model confidence set is mildly liberal with exactly tied models** at the default block length (full set kept about 86 to 88% of the time against a nominal 90%); `arch` gives identical p-values on the same indices.
- Diebold-Mariano with the HLN correction over-rejects at long horizons in small samples (about 7.7% for n=60, h=5).
- Automatic block length is erratic below about 100 observations.
- Not reproduced from a published numerical example: Ledoit-Wolf, reality check, SPA, PBO, DM, Clark-West, Giacomini-White. They are validated by independent recomputation, `arch`/`statsmodels` cross-checks and calibration. The Bailey and Lopez de Prado deflated-Sharpe example is reproduced. Journal page citations in docstrings were not machine-verified (the reference checker was unavailable).

## Later milestones: things worth knowing

- **Forecasting.** A cell is scored only where every model produced a forecast (common sample). Tests run on per-period cross-sectional mean losses. Diebold-Mariano on squared error of a variance forecast is unreliable when returns have heavy tails (in the GARCH test world the loss differential has no finite variance); use QLIKE. Gradient boosting is pinned to one thread for reproducibility. GARCH and HAR are not flagged as baselines, so they cannot be the benchmark.
- **Real-data check.** On BTC and ETH, 2019 to January 2025, GARCH, EWMA and HAR all beat the random-walk variance forecast for 5-day variance on QLIKE (run T000018 in the local record, family `crypto-vol-forecast`); on squared error the differences were not significant.
- **Bootstrap histories** resample whole rows in blocks. A link at horizon h survives a block join with probability about (1 - 1/block)^h, so distributions of a real effect are shrunk toward zero. The automatic block rule also looks at absolute returns and feature persistence.
- **MCP.** SDK 2.3.0 uses constructor handlers, not the 1.x decorators. Changing any tool schema fails the snapshot test until it is regenerated with `QUANTLAB_UPDATE_MCP_SNAPSHOT=1 uv run pytest tests/mcp/test_mcp_contract.py -k snapshot`. `tests/mcp/conftest.py` allows unix sockets only (the asyncio loop needs a socket pair).
- **Agent.** The current Anthropic API version rejects `temperature` and has no seed, and neither provider path uses forced tool choice. A hosted model is built only if its prices are configured, because spend caps need them. Gated tool calls are never executed by the loop: they become pending confirmations that only `Agent.confirm()` (the user saying yes in the chat UI) runs.
- **Knowledge.** The injection screen runs before any model sees a document; it has false positives by design. Summary fields sharing 12 or more consecutive words with the source are blanked. `knowledge_ingest` is the one tool that accepts a URL, and only on the allow-list.
- **Sandbox.** Custom signals are referenced as `custom:<hash>` and resolved through `signals.use_signals(...)` around a run, with the session opened by the tool layer. A failed conformance result is final for that hash.
- **Status table** counts trials by the ledger rule (backtest, forecast and ad hoc kinds only).

## Second session additions

- **Container sandbox verified.** Two defects appeared only in the container: an address-space limit equal to the memory limit broke imports on Linux, and a process running as PID 1 ignores the CPU-limit signal. Fixed (no address-space limit under a memory cgroup; `--init`). The command sandbox used for the build cannot reach the Docker socket, so container tests skip there and must be run outside it.
- **Forecast hypotheses.** The advance power estimate (ADR 0012) uses the spread of the loss differential between the benchmark and two fixed stand-in models (never the candidate), the more cautious one: on real BTC 1.15x the measured figure at 1 day, 1.34x at 7, 2.15x for 30-day ranges, 1.16x for 30-day volatility; the old benchmark-only proxy was 10.3x, 6.1x, 5.1x and 1.5x. Long-horizon quantile forecasts stay about 2-3x cautious. `refit_frequency` and `window` checks tell you nothing for parameter-free models such as EWMA. Diebold-Mariano is conservative for nested models. With QLIKE and a random-walk benchmark at horizon 1 the benchmark's loss explodes when a day's realised variance is near zero; use a longer horizon.
- **`make test-stats`** now collects every test marked slow, including the calibration test in `tests/research`.
- **Simulation runs** are derived from a recorded backtest: the underlying spec is run or reused as a counted trial, and the simulation is stored as an artefact beside it. The family overfitting null uses only trials with identical dates and warns when it had to leave some out (the p-value is then too small).
- **PDFs** are read with pypdf (text layer only, 200 pages, no OCR); tested on generated files, not yet on a real paper. A PDF cut short by a limit does not yet add a note to its card.
- **arXiv fetch** was exercised once against the live API and worked. Cards made without an extraction model default to kind `strategy`.
- **Rich markup.** Square brackets in console output are parsed as markup; print model-derived text with `markup=False` or avoid brackets.

## Paused state, 2026-12-09

Work was paused on the user's request. `build/core` is tested; unfinished, untested changes from three stopped background tasks (hyperparameter tuning, French factor adapter and attribution, sandboxed forecast models) are on branch `wip/paused-agents`. See the top of `todo.md`. H-2026-0003 (GARCH variance forecast, BTC and ETH) is promising on exploration data; its holdout is unspent.

## 2026-12-10, fifth session

Hyperparameter tuning finished on branch `build/tuning`: the tuning files were taken from `wip/paused-agents` (only those; the French adapter and sandbox models stay parked there), reviewed, and covered by `tests/engines/forecast/test_fc_tuning.py`, two tests in `tests/research/test_research_forecast_runner.py` and `tests/stats_slow/test_calibration_tuning.py`. The parked code needed no fix beyond storing the tuning record with the run (`forecast_runner.save/load`). Counting rule: a tuned model is one selection opportunity; the search is in the spec hash (ADR 0003 addendum). Spec hashes without a search were checked against hashes computed on `build/core`. Tuning took about 35-60 s per 30-seed calibration test; keep grids small in tests.

Factor data and attribution finished on `build/factors` (branched from `build/tuning`). Taken from `wip/paused-agents`: `data/adapters/french.py` and its tests, the `AttributionSpec` part of `domain/hypothesis.py` (not `universe_variants` or `power_method`). New: `research/attribution.py` (bars assigned to the UTC date of their end minus 1 us, compounded between factor dates; factor data read in exploration scope just before the factor dataset's holdout boundary), `Evaluation.attribution`, report lines, `quantlab data french`. Net returns are not reduced by RF (engine returns are excess of cash); RF is refused as a factor. The live French test was changed to read up to the holdout boundary instead of subclassing `AccessScope`.

Custom forecasting models finished on `build/sandbox-models` (from `build/core` after merging tuning and factors, and after the manual). The whole parked `src/quantlab/sandbox/` was taken, including its hardening of signals. New: `sandbox/model_conformance.py` (runs the real driver), registry functions, `models.registry.use_models`, `tools/custom.py` resolving models, `quantlab model register / list`, two tools, `NothingToScore` in the driver. Found and fixed a look-ahead route: module-level state in a reused child across passes. `SandboxSession.request` now restarts the child when decision time goes backwards. Image labelled `quantlab.client_sha256`; a stale image is reported as unavailable. Docker commands must run outside the command sandbox (`dangerouslyDisableSandbox`), as must `pytest tests/sandbox` to exercise containers.
