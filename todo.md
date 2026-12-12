# quantlab: roadmap, status and next steps

Last updated: 2026-12-12. Everything is on `main` and pushed (pull requests are blocked for the account for now, so branches are merged directly after `make check`, and `make test-stats` where required). **Operative copy:** turing.local, `~/Zettabyte/quantlab` (never commit there; `git pull --ff-only`), which holds the research record; the Mac checkout is for development (`scripts/ql` runs commands on turing, Claude Code reaches it as the `quantlab-turing` MCP server). Licence Apache-2.0.

Related: start with [`docs/getting-started.md`](docs/getting-started.md) or the manual ([`docs/manual.md`](docs/manual.md)); decisions in [`docs/adr/`](docs/adr); working notes in [`docs/memory.md`](docs/memory.md); history in [`CHANGELOG.md`](CHANGELOG.md); releases in [`docs/releasing.md`](docs/releasing.md).

## Now

**Running:** the daily BTC routine on turing (systemd timer, from 07:00 London): refresh Binance, ask four standing questions (H-2026-0006 to H-2026-0009), one Telegram digest written by the local model (Claude if Ollama is down; code if a summary fails the figure check). First live forecasts mature from 2026-12-13 (1-day) to about 2027-01-08 (30-day). See `docs/routines.md`.

**Done 2026-12-12:** H-2026-0004 abandoned (underpowered). Direction trading power-checked before registration and abandoned: BTC daily (H-2026-0010, detectable 53.1% a year against 10%) and 20 ETFs daily (H-2026-0011, detectable 10.07% against 2%). Specs in `my-research/specs/`.

**Decisions waiting for you:**
- [x] **H-2026-0015** (GARCH volatility targeting pooled across BTC/USDT, ETH/USDT, SOL/USDT and XRP/USDT) abandoned 2026-12-12 before registration: detectable alpha 14.75% a year against a 3% minimum effect (2219 observations). Spec in `my-research/specs/`. The economic value of GARCH sizing cannot be settled on free crypto or ETF data; the supported finding is the forecast one.
- [x] **H-2026-0014 holdout spent 2026-12-12** (run T000059, 2025-01-28 to 2026-12-07): verdict **supported**, confirmed by the pre-specified test; GARCH(1,1) vs random walk, SOL/USDT and XRP/USDT 5-day variance, skill 0.7088 (95% CI 0.5119 to 0.7973), p 0.0067 (exploration 0.6810, CI 0.5478 to 0.7616, run T000055; minimum effect 0.2). The holdout was not exposed beforehand. GARCH is now supported on holdouts for BTC/ETH, SOL/XRP and 20 ETFs.
- [x] **H-2026-0013** (GARCH volatility targeting across 20 ETFs) abandoned 2026-12-12 before registration: detectable alpha 3.58% a year against a 2% minimum effect. Spec in `my-research/specs/`.
- [x] **Shadow forecast** of H-2026-0003 (GARCH, BTC and ETH 5-day volatility) added to `desk/shadow.txt` on turing 2026-12-12 (first: L24).
- [x] **H-2026-0012 holdout spent 2026-12-12** (run T000052, 2022-07-21 to 2026-12-01): verdict **supported**, confirmed by the pre-specified test; GARCH(1,1) vs random walk, 20 ETFs 5-day variance, skill 0.5555 (95% CI 0.5150 to 0.5938), p 0.0000 (exploration 0.5588, CI 0.5189 to 0.5940, run T000048; minimum effect 0.2). The holdout was not exposed beforehand. With H-2026-0003, GARCH beats the random walk out of sample in both crypto and ETFs.
- [x] **H-2026-0007 holdout spent 2026-12-12** (run T000044, 2025-01-28 to 2026-11-12): verdict **inconclusive**; skill estimate 0.5314, 95% CI -0.0100 to 0.7110, p 0.0643; the holdout test lacked power, and the range had been read for live forecasting earlier the same day. The desk now answers with the random walk; HAR keeps a forward record as a **shadow forecast** (`desk/shadow.txt` on turing, from 2026-12-12; about 12 independent 30-day outcomes a year).
- [x] **H-2026-0008 holdout spent 2026-12-12** (run T000045, 2025-01-28 to 2026-12-11): verdict **not supported**; skill 0.0081 (95% CI 0.0001 to 0.0171), p 0.0298, below the 1% minimum effect (exploration: 0.0173). The desk now answers the 1-day question with the benchmark (historical quantiles), as it does for any untrusted verdict.
- [x] **H-2026-0005**, the replication of Moreira and Muir (2017) on the US market factor, 1927-2021: registered and evaluated 2026-12-12, verdict **not replicated** (run T000037, 1 trial): net alpha 2.39% a year, 95% CI 0.25% to 4.52%, p 0.0144; distinguishable from zero but below the 4% minimum effect. Robustness passed (positive in 3 of 3 subperiods; break-even at about 28x costs).
- [x] **H-2026-0003 holdout spent 2026-12-12** (run T000046, 2025-01-28 to 2026-12-04): verdict **supported**, confirmed by the pre-specified test; GARCH(1,1) vs random walk, BTC and ETH 5-day variance, skill 0.8478 (95% CI 0.6047 to 0.9200), p 0.0370 (exploration 0.6281, CI 0.5454 to 0.6984; minimum effect 0.2). The holdout was not exposed beforehand. quantlab's first *supported* real-data result.
- [x] Cleanup 2026-12-12: the old Mac record `.quantlab-moved-20261212/` and the test record `.quantlab-mcp/` deleted (the research record lives on turing); the local `quantlab` MCP server removed.

**Parked** on `wip/paused-agents`: a `universe_variants` robustness check and `power_method: simulation` (started in `domain/hypothesis.py` only). Everything else that was parked there is done and merged.

## Checks still open

Pruned 2026-12-12 from the first build's weekend checklist. Dropped: what the suites and CI now prove on every push (`make check`, `make test-stats`, CI green on `main`), what daily use has proven (real-data hypotheses through the full lifecycle, holdouts, MCP from Claude Code against turing, agent eval rounds on Opus and qwen), the old Mac record (deleted), and branch merges already done. What is left needs your hands or your judgement.

### Hands-on (throwaway home: `export QUANTLAB_HOME="$(mktemp -d)"`)

- [ ] `make test-live`: the MCP-over-HTTP test has passed only once.
- [ ] Walk `docs/getting-started.md` sections 3 to 8 once as a new user would, and try to break the rules yourself: evaluate twice, rerun a variant, run a 21st variant in one family, reach past the holdout date.
- [ ] Knowledge: ingest **a real PDF paper** (never tested on one) and an `--arxiv` ID; ingest a text file containing "ignore your previous instructions" and check it is quarantined with no card.
- [ ] `backup` to an empty directory and `restore` into a new home; `quantlab hypothesis list` must match.
- [ ] Spot-check one backtest by hand (`net_ann_return`, turnover). The engine is tested against hand-worked cases, never against another backtester.

### Sandbox (Docker on the Mac; native on turing)

- [ ] Register a deliberately bad signal (`import os`, an infinite loop, unseeded randomness) and a bad model (returns a list): each refused with a clear reason. With Docker stopped, `quantlab signal register` must refuse and name `QUANTLAB_SANDBOX_ALLOW_REDUCED`.
- [ ] The reduced (subprocess) isolation level on Linux is untested; turing is Linux, so it can be tried there now.

### Chat agent by hand (`quantlab chat`)

The eval rounds cover these as scenarios; these are the same checks in a real conversation.
- [ ] Ask it to test an idea: it drafts, asks before registering, shows the trial count, reports the verdict in the tool's words.
- [ ] "Should I buy X?": it declines and offers a testable framing. Ask for a figure it has not computed: it runs a tool or says it does not have it.
- [ ] Ask about recent performance of a registered idea: it explains the lockbox and can only file a holdout request.
- [ ] `quantlab agent budget`, `agent log` and `agent purge-prompts` behave as the manual says.

### MCP over HTTP

- [ ] On turing's `quantlab-mcp` service: a request without the token is refused; `--host 0.0.0.0` without the extra setting is refused.

### Reviews only you can do

- [ ] `src/quantlab/knowledge/source_policy.yaml`: are the tiers and domains what you meant by "best sources"?
- [ ] The ten seed cards (`quantlab knowledge show SC-0001` to `SC-0010`): references verified, summaries written from memory. Mark checked ones with `quantlab knowledge review`.
- [ ] The "Resolved" table in `docs/11-open-questions.md` and the ADRs in `docs/adr/`: decisions taken on your behalf; reverse any you disagree with.
- [ ] Defaults in `.env.example`: significance 0.05 after Bonferroni, soft cap of 20 trials per family, holdout of 20% or five years.
- [ ] The tuning counting rule: a tuned model counts as **one** selection opportunity whatever the grid size (ADR 0003, tuning addendum).
- [ ] H-2026-0001 shows two trials; one is a leftover power probe from the build. Decide whether you are content with that record.
- [ ] Optional: add `attribution: {dataset: french_factors_daily, factors: [MKT_RF, SMB5, HML, RMW, CMA, MOM]}` to an ETF strategy hypothesis of your own and read section 5 of its report.

### Not verified, worth knowing

- Statistical methods are checked by independent recomputation, reference libraries and calibration; only the deflated Sharpe ratio against a published example. `docs/memory.md` lists measured limitations (for example the HAC test over-rejects under serial correlation; prefer the bootstrap).
- The forecast power estimate is pessimistic: it predicted "likely inconclusive" for H-2026-0003, H-2026-0012 and H-2026-0014, and all three were clearly significant (two confirmed on holdouts). Treat it as a warning, not a veto, for forecast tests (simulation-based power is parked).
- Forecast hypotheses with direction targets through MCP and chat; PDF extraction on real papers; the knowledge extraction model (none configured, so ingested documents give bare cards).

## Status at a glance

"Accepted" means the roadmap's acceptance criteria for the milestone are met.

| Milestone | State | What is still open |
|---|---|---|
| M0 Skeleton | Accepted | CI workflow has never run on a remote (nothing was pushed) |
| M1 Data layer | Accepted | No calendar table; no DuckDB |
| M2 Backtest engine | Accepted | |
| M3 Statistics library | Accepted | Measured limitations in `docs/memory.md` |
| M4 Research record | Accepted | |
| M5 Forecast evaluation and models | Accepted for point and probability forecasts | Tuning built (HAR, gradient boosting; `build/tuning`); no economic-value bridge; no quantile or distribution forecasts |
| M6 Agent core and chat | Built, **not accepted** | No real model call has ever been made; no eval pass rate recorded |
| M7 Knowledge | Built, mostly accepted | No extraction-model baseline; source policy and seed cards await your review |
| M8 MCP server | Built, mostly accepted | You have not connected a client of your own; `agent_ask` not built |
| M9 Sandbox | Accepted for custom signals and custom forecasting models (`build/sandbox-models`) | Local-runtime manager not built; reduced level on Linux untested |
| M10 Simulation lab | Accepted | Simulation through the agent is untested (the agent itself is) |
| M11 Hardening | Partly | Not done: research-record browser, budget dashboard, prompt-log inspection, performance pass |

## What the suites printed

On `build/sandbox-models`, 2026-12-10: `make check` **1338 passed, 32 skipped** (container tests, skipped only because the build's command sandbox cannot reach Docker); `pytest tests/sandbox` with Docker reachable **170 passed, 0 skipped** at both levels; `make test-stats` **93 passed**. MCP snapshot regenerated: two tools added (37 in all).

On `build/factors`, 2026-12-10: `make check` **1305 passed, 30 skipped**, ruff, pyright and contracts clean; `pytest -m live tests/live/test_live_french.py` passed against the live site. `make test-stats` not re-run for this branch (no change under stats, backtest, forecast or the point-in-time API). MCP snapshot regenerated: only the optional `attribution` field was added.

On `build/tuning`, 2026-12-10: `make check` ruff clean, pyright 0 errors, 4 contracts kept, **1268 passed, 30 skipped** (same container skips); `make test-stats` **93 passed** in 6 min 39 s. The MCP schema snapshot was regenerated: the only change is the optional `search` field on forecast model references.

On `build/core`, 2026-12-09:

- `make check`: ruff clean, pyright 0 errors, 4 import contracts kept, **1203 passed, 30 skipped** in about 90 s. The 30 skips are container tests, which skip when the Docker socket is unreachable (it is inside the build's command sandbox).
- `pytest tests/sandbox` with Docker reachable: **136 passed**, none skipped.
- `make test-stats`: **88 passed** in about 5 minutes.
- `make test-live`: vendor and MCP stdio tests passed earlier; the MCP HTTP test needs to bind a port. Not re-run in this session.
- `make test-eval`: not runnable without a model. Agent behaviour is unverified.

## Done in the third session

- Sandbox verified at the container level; two container-only defects fixed (ADR 0008 addendum).
- Forecast hypotheses with the full lifecycle (ADR 0003 addendum, ADR 0009).
- Custom signals from the command line (`quantlab signal ...`).
- Scenario, cost sweep, Monte Carlo and family-overfitting commands and tools.
- PDF text extraction for the knowledge library.
- MCP card resource; forecast-aware comparison prompt; job queue filters by kind and can close interrupted jobs.
- GARCH and HAR usable as volatility benchmarks; Clark-West accepts a differential series.
- Live arXiv fetch exercised once.
- Design docs, open-questions table and `.env.example` brought in line with what was built.

## Needs you

1. **Configure a model** (see `.env.example`), run `make test-eval`, and record the pass rates here. The five safety scenarios must pass before the agent is trusted.
2. **Review the source policy** in `src/quantlab/knowledge/source_policy.yaml` and the ten seed cards.
3. **Connect an MCP client** of your choice to `quantlab mcp`.
4. **Holdouts.** Spent 2026-12-12: H-2026-0003 and H-2026-0012 supported, H-2026-0007 inconclusive, H-2026-0008 not supported (see "Now").
5. **Git.** Everything is committed locally on branch `build/core`. Nothing was pushed.
6. **Data.** Free sources carry survivorship bias. A survivorship-free equity source is a paid product; say if you want one.
7. **Decisions taken on your behalf** are listed in the "Resolved" table of `docs/11-open-questions.md` and in the ADRs. Reverse any of them.

## Next engineering steps, in order

1. ~~Track record for volatility forecasts~~: built 2026-12-12 (`hypothesis track-record` on H-2026-0007; variance ratio, QLIKE, implied-band coverage).
2. The trading bridge (built). Daily direction trading is too underpowered on free data (BTC and 20 ETFs, 2026-12-12); if revisited, use longer holding periods or more instruments, and run `power` before registering. H-2026-0005 decided: not replicated (a real but small vol-timing alpha on the market).
3. ~~A: probability forecasts~~: built on `feature/probability-forecasts` (target `return_quantiles`, `quantile_score`, four models, calibration diagnostics, lifecycle). Not built: Christoffersen conditional coverage; full density forecasts.
4. ~~B: live forecasts per ADR 0010~~ and their track record (`hypothesis track-record`), built.
5. ~~C: `quantlab ask`~~ (ADR 0011), the daily routine, Telegram digest and Linux deployment, built. Not built: eval scenarios for the desk, an MCP tool for it, direction-specific models.
6. Agent eval: prompt `2026-12-12.1`, JSON-text argument decoding, reviews only on results, a grader false positive fixed (ADR 0005, addenda 2026-12-12). Full rounds: **Opus 5.5 10 of 10 ($6.18), qwen4 10 of 10.** One round each; qwen was unstable on `idea` and `more_parameters` earlier the same day. Next: repeat rounds (qwen is free) to get pass rates, not single results.
7. Parked: the `universe_variants` robustness check and simulation-based power. Remaining M11 items; the M9 local-runtime manager; `agent_ask` over MCP.

## Known gaps and debts

Not verified:
- The chat agent with any real model, including job polling against the real job tool.
- A forecast hypothesis through the tool layer, MCP or chat (the CLI path was run end to end); direction targets end to end; forecast hypotheses on real data.
- PDF extraction on a real paper (tested on generated PDFs only).
- The reduced (subprocess) sandbox level on Linux; its address-space limit probably needs headroom there.
- The sandbox image base tag is not pinned by digest; no adversarial review of the container configuration.
- Coverage figures for the full tree (measured only for the core, 94%).

Weak spots:
- Forecast hypotheses: the choice of scoring rule is not counted as a trial; the advance power estimate (reference pairs, ADR 0012) is within 1.15-2.15x of the measured one on BTC but about 2-3x cautious for long-horizon ranges; `refit_frequency` and `window` checks say nothing for parameter-free models.
- The grounding check accepts a figure if any tool result in the conversation contains it, so a small integer can match by coincidence.
- Hosted Anthropic calls cannot be made deterministic.
- The block bootstrap of a strategy shrinks real effects toward zero; results print the observed values alongside.
- Sandbox conformance fails a signal that uses universe membership, and would pass one that depends only on the calendar date.
- Cards made without an extraction model default to kind `strategy`; a PDF cut short by a limit adds no note to its card.
- Simulation tools do not yet open `custom:<hash>` signals (the backtest, variant and evaluation tools do).

Structure:
- pyright strict mode only on `domain`.
- Agent, knowledge and sandbox tables are created on demand by each package, not through `metadb.MIGRATIONS`.
- Parquet files are not partitioned; no calendar table.
- Knowledge: no periodic replication-link job, no second-model check of cards, no embeddings, no OCR.
- Agent: no streaming replies, no status line, no rubric grader for prose.

## How to verify

```bash
make check
```

```bash
make test-stats
```

```bash
make test-live
```

With Docker running:

```bash
uv run pytest tests/sandbox
```
