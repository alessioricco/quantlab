# Working notes

Things learned while building that are not obvious from the code. Update when they change.

## Environment

- On the first build machine `uv` was an x86 binary under Rosetta and picked an x86 Python, which makes polars warn about missing CPU features. Force a native interpreter: `UV_PYTHON=cpython-3.13-macos-aarch64-none`.
- In a sandbox where `~/.cache/uv` is not writable, set `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` to project-local directories (`.uv-cache`, `.uv-python`, both git-ignored) and `UV_NO_SYNC=1` after syncing so `uv run` does not try to rebuild the package offline. Editing `pyproject.toml` forces a re-sync that needs network.
- `QUANTLAB_HOME` defaults to `~/.quantlab`. The build session used `./.quantlab` (git-ignored); it holds the Binance and Yahoo snapshots and hypotheses H-2026-0001 and H-2026-0002.
- The `mcp` extra does not install here (`cryptography` build failure). Deferred to M8.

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
