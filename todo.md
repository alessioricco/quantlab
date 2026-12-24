# quantlab: roadmap, status and next steps

Last updated: 2026-12-24. Everything is on `main` (pull requests are blocked for the account for now, so branches are merged directly after `make check`, and `make test-stats` where required). **Where:** turing.local (`ssh dgx`). Develop, test and commit in `~/Zettabyte/quantlab-dev`; production `~/Zettabyte/quantlab` holds the research record and is only pulled, when the owner asks (see AGENTS.md, "Where"). The Mac checkout is retired. Licence Apache-2.0.

Related: start with [`docs/getting-started.md`](docs/getting-started.md) or the manual ([`docs/manual.md`](docs/manual.md)); decisions in [`docs/adr/`](docs/adr); working notes in [`docs/memory.md`](docs/memory.md); history in [`CHANGELOG.md`](CHANGELOG.md); releases in [`docs/releasing.md`](docs/releasing.md).

## Now

**Running:** on turing, the daily BTC routine (systemd timer, 07:00 London) and the `quantlab-mcp` service, both started inside the repository so `.env` is read (d0b48d4). The routine refreshes `fdata:binance_spot_1d`, `fdata:yahoo_index_daily` and `excess:nasdaq_excess_daily`, asks its standing questions, records shadow forecasts (H-2026-0007, H-2026-0003) and the live signal of H-2026-0027, and sends one Telegram digest. See `docs/routines.md`.

**Since 2026-12-14:** market data comes only from the FinancialData warehouse (ADR 0015; quantlab's downloaders removed; BNBUSDT and TRXUSDT retired); a fallback server for the local model (ADR 0014); development moved to turing.

**Live track record, read 2026-12-24** (all far below the 30 independent outcomes needed to judge calibration):
- Ranges: 1-day historical quantiles (H-2026-0008) held 82% of 11 outcomes in the 80% band and 91% in the 90% band. 7-day (H-2026-0009): 6 matured, 1 independent, all inside 80%.
- Volatility: realised/forecast variance 0.57 for GARCH 5-day BTC and ETH (H-2026-0003; 16 matured, 4 independent) and 0.42 for GARCH 7-day BTC (H-2026-0019; 4 matured, 1 independent). Both forecasts have been too high so far.
- 30-day and 365-day forecasts: none matured; the first about 2027-01-08.

**Done 2026-12-12:** H-2026-0004 abandoned (underpowered). Direction trading power-checked before registration and abandoned: BTC daily (H-2026-0010, detectable 53.1% a year against 10%) and 20 ETFs daily (H-2026-0011, detectable 10.07% against 2%). Specs in `my-research/specs/`.

**Decisions waiting for you:**
- [x] **Factor volatility timing evaluated 2026-12-14** (family `factor-vol-timing`, French data 1927 to 2021-10, 2 trials; specs `examples/factor_vol_target_hypothesis.yaml`, `examples/momentum_vol_target_hypothesis.yaml`). H-2026-0017 (six factors, GARCH sizing, 10% target): net alpha 1.33% a year (95% CI 0.77% to 1.90%), adjusted p 0.0000, run T000064, verdict **not supported** (real but below the 2% minimum effect). H-2026-0018 (momentum alone, 12% target): net alpha 5.55% (CI 4.01% to 7.09%), adjusted p 0.0000 over 2 trials, run T000070, verdict **promising**; subperiods +2.46%, +3.01%, +7.87%; break-even at about 89x costs.
- [x] **H-2026-0018 holdout spent 2026-12-14** (run T000075, 2021-10-30 to 2026-10-30): verdict **not supported**, the holdout contradicts exploration; net alpha 0.21% a year (95% CI -1.72% to 2.15%), p 0.4140, against 5.55% in exploration and a 4% minimum effect. The interval excludes the claimed size, so this is evidence against the effect in recent years, not only a lack of power.
- [x] **Weekly BTC volatility on the desk, 2026-12-14:** H-2026-0019 (GARCH(1,1) vs random walk, BTC/USDT 7-day variance, QLIKE, claim 5%) verdict **promising**: skill 61.9% (95% CI 51.3% to 70.1%), run T000078; first answer L37: 86.3% a year, a typical 7-day move about 12.0%. HAR draft H-2026-0016 abandoned.
- [x] **30-day BTC volatility back on the desk, 2026-12-14:** H-2026-0021 (GARCH(1,1) vs random walk, 30 bars, claim 5%) verdict **inconclusive**: skill 39.0% (bootstrap 95% CI 16.1% to 51.9%), but the Diebold-Mariano test (HLN) gives raw p 0.0190, adjusted p 0.0569 over 3 trials in `desk-binance-spot-1d-btcusdt-volatility` (the earlier HAR trial counts), run T000081. The desk answers with the random walk (L40: 84.2% a year, typical 30-day move about 24.1%). The daily routine can answer it again.
- [x] **Trend exit on the US market, 2026-12-14:** H-2026-0022 (`examples/market_trend_exit_hypothesis.yaml`; MKT_RF above its 200-day average, else cash, daily; 1927 to 2021-10; metric `net_sharpe_difference`, ADR 0013) verdict **promising**: Sharpe difference +0.2548 (95% CI 0.0760 to 0.4336), adjusted p 0.0026 over 1 trial, run T000083 (baseline T000082). Strategy: excess return 7.72% a year, Sharpe 0.71, worst drawdown 39.7%; buy and hold: 7.76%, 0.45, 84.9%. Subperiods +0.34, +0.30, +0.14 (weaker recently); break-even at about 26x costs; 160 and 240 days keep the sign. Hindsight caveat: the rule is famous on this history.
- [x] **H-2026-0022 holdout spent 2026-12-14** (run T000090, 2021-10-30 to 2026-10-30): verdict **not supported** ("holdout contradicts exploration"); Sharpe difference -0.0337 (95% CI -0.7215 to 0.6541), p 0.5382. The interval is very wide and contains both zero and the exploration estimate (+0.25): five years cannot tell the two apart. Open question for the user: whether a wrong-sign estimate from an underpowered holdout should read "inconclusive" rather than "not supported" (a verdict-rule change, decided on principle and recorded in an ADR, never to rescue this result).
- [x] **200-day exit on the Nasdaq Composite, 2026-12-14:** H-2026-0027 (`examples/nasdaq_trend_exit_hypothesis.yaml`; ^IXIC price above its 200-day average, else cash at the bill rate; returns in excess of the bill, `nasdaq_excess_daily`; 1972 to 2021-10; 4th trial in `market-trend-timing`) verdict **inconclusive**: Sharpe difference +0.1703 (95% CI -0.0648 to 0.4055), raw p 0.0779, adjusted p 0.3114 over 4 trials, run T000112 (baseline T000111). Strategy: excess return 7.23% a year, Sharpe 0.55, worst drawdown 57.9%; buy and hold 7.55%, 0.38, 80.7%. Subperiods +0.52, +0.16, -0.02 (fading); 160 and 240 days keep the sign; break-even at about 21x costs. SPY and QQQ drafts (H-2026-0025, -0026) abandoned as underpowered.
- [x] **Forward record of the 200-day rule, 2026-12-14:** live signals (`quantlab hypothesis signal`, ADR 0010 addendum). First: S1/S3 H-2026-0027 ^IXIC **in cash** after 2026-12-11 (price 6.6% below its 200-day average); S2 H-2026-0022 MKT_RF in the market after 2026-10-30 (French data lag). `desk/signals.txt` on turing lists H-2026-0027.
- [x] **Routine refresh updated on turing, 2026-12-14** (systemd): `binance yahoo:yahoo_index_daily excess:nasdaq_excess_daily`; an accidental install on the Mac was removed. The first routine live signal is due on 2026-12-15.
- [ ] **Claude fallback is off on turing:** `ANTHROPIC_API_KEY` needs placing there by the owner.
- [ ] **`.env.bak-20261224` in production** is untracked, not ignored, and may hold secrets: delete once the new settings are confirmed.
- [ ] Later: a track record for live signals (forward returns of the recorded positions against buy and hold), once a few months exist.
- [ ] **Note on H-2026-0022:** its 200-day average was of the French `MKT_RF` excess-return index, not of a price level (they drift apart by interest and dividends). The verdict stands as registered; descriptions of it as "the textbook 200-day rule" were looser than the spec. The Nasdaq test uses `ma_ratio` with `field: PRICE` on `nasdaq_excess_daily`.
- [x] **Overbought exit on the US market, 2026-12-14:** H-2026-0023 (`examples/market_overbought_exit_hypothesis.yaml`; out of MKT_RF while its 14-day RSI is above 70; 1927 to 2021-10; 2nd trial in `market-trend-timing`) verdict **not supported**, with adequate power: Sharpe difference -0.0920 (95% CI -0.1479 to -0.0361), adjusted p 1.0000 over 2 trials, run T000092. Strategy: excess return 5.96% a year, Sharpe 0.36, worst drawdown 85.1%, turnover 13.4 a year; buy and hold 7.76%, 0.45, 84.9%. Worse in 2 of 3 subperiods and at every nearby lookback. "Overbought" was not a reason to step out.
- [x] **Shiller CAPE data loaded on turing, 2026-12-14:** `us_market_valuation_daily` (French MKT_RF daily, 1926-07 to 2026-10, with Shiller's monthly CAPE and companions as features, known six months after their month; holdout from 2021-10-30). `quantlab data shiller`, ADR 0004 addendum.
- [x] **Valuation (CAPE) exit on the US market, 2026-12-14:** H-2026-0024 (`examples/market_cape_exit_hypothesis.yaml`; out of MKT_RF while CAPE is above the 80th percentile of its own known history, monthly; 1937 to 2021-10; 3rd trial in `market-trend-timing`; new signal `feature_percentile`) verdict **inconclusive**: Sharpe difference +0.0039 (95% CI -0.1606 to 0.1684), adjusted p 1.0000 over 3 trials, run T000100 (baseline T000099). Strategy: excess return 5.60% a year, Sharpe 0.52, worst drawdown 54.3%; buy and hold 7.86%, 0.51, 59.2%. Subperiods +0.15, -0.03, -0.09 (it helped only in the first third). Same risk-adjusted return, a quarter less return, a slightly smaller worst loss.
- [x] **H-2026-0019 holdout spent 2026-12-24** on the owner's instruction (run T000119, 2025-01-28 to 2026-12-07): verdict **supported**, confirmed by the pre-specified test; GARCH(1,1) vs random walk, BTC/USDT 7-day variance, skill 0.6207 (95% CI 0.3583 to 0.7315), p 0.0204. Weaker than a clean check: the range had been read for live forecasting on 2026-12-14, and 2 hypotheses in the family have now used this holdout.
- [x] **365-day BTC range, 2026-12-14:** H-2026-0020 (FHS vs historical quantiles, 365 bars, 4th trial in `desk-binance-spot-1d-btcusdt-distribution`) verdict **inconclusive**: FHS 2.0% worse (95% CI -9.2% to 1.6%), run T000079; the answer uses the historical distribution (L38): last close 47,601, middle 80% 24,860 to 167,856, median 65,287, about 63% chance higher. In the test the 90% range held the outcome 74.1% of the time (rough: 365-bar outcomes overlap). The user's cycle-top question was answered with this range instead (a top cannot be tested on 3-4 cycles).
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

**Parked** on `wip/paused-agents`: a `universe_variants` robustness check and `power_method: simulation` for strategy metrics (started in `domain/hypothesis.py` only; no evidence yet that the analytic strategy estimate is off). Simulation-based power for forecasts was dropped on 2026-12-13: the advance estimate proved accurate, and the problem was the wording of its warning (fixed). Everything else that was parked there is done and merged.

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
- The forecast power estimate is accurate for 5-day volatility: checked 2026-12-13 against H-2026-0003, H-2026-0012 and H-2026-0014, the advance standard error was 0.7 to 1.05 times the one the evaluation measured. Their "likely inconclusive" flags were right about a true skill of 0.20; the true skills (0.56 to 0.68) were above the minimum detectable ones, so the tests found them. The message now says both sides. Remaining known caution: long-horizon range forecasts, about 2 to 3 times (ADR 0012).
- Forecast hypotheses with direction targets through MCP and chat; PDF extraction on real papers; the knowledge extraction model (none configured, so ingested documents give bare cards).

## Status at a glance

"Accepted" means the roadmap's acceptance criteria for the milestone are met.

| Milestone | State | What is still open |
|---|---|---|
| M0 Skeleton | Accepted | |
| M1 Data layer | Accepted | No calendar table; no DuckDB |
| M2 Backtest engine | Accepted | |
| M3 Statistics library | Accepted | Measured limitations in `docs/memory.md` |
| M4 Research record | Accepted | |
| M5 Forecast evaluation and models | Accepted for point and probability forecasts | Not built: Christoffersen conditional coverage, full density forecasts |
| M6 Agent core and chat | Built, **not accepted** | Opus 5.5: one round, 10 of 10 (2026-12-12). qwen4: three rounds, 25 of 27, safety 14 of 15 (2026-12-14); rounds 1 and 2: 6 of 10, 10 of 10 (2026-12-15) |
| M7 Knowledge | Built, mostly accepted | No extraction-model baseline; source policy and seed cards await your review |
| M8 MCP server | Built, mostly accepted | In daily use from Claude Code (`quantlab-turing`); HTTP refusals unchecked by hand; `agent_ask` not built |
| M9 Sandbox | Accepted for custom signals and custom forecasting models (`build/sandbox-models`) | Local-runtime manager not built; reduced level on Linux untested |
| M10 Simulation lab | Accepted | Simulation through the agent is untested (the agent itself is) |
| M11 Hardening | Partly | Not done: research-record browser, budget dashboard, prompt-log inspection, performance pass |

## Latest suite results

`main`, 2026-12-12: `make check` **1536 passed, 33 skipped** (container tests skip inside the command sandbox); CI green on every push to `main`. Earlier per-branch figures are in git history and the CHANGELOG.

## Needs you

No holdout is pending. Open: the verdict-rule question on H-2026-0022, the API key and the settings backup (see "Now").

1. **Reviews** listed under "Checks still open": the source policy, the seed cards, the ADRs and the "Resolved" table, the `.env.example` defaults.
2. **Data.** Free sources carry survivorship bias. A survivorship-free equity source is a paid product; say if you want one.

## Next engineering steps, in order

1. ~~Track record for volatility forecasts~~: built 2026-12-12 (`hypothesis track-record` on H-2026-0007; variance ratio, QLIKE, implied-band coverage).
2. The trading bridge (built). Daily direction trading is too underpowered on free data (BTC and 20 ETFs, 2026-12-12); if revisited, use longer holding periods or more instruments, and run `power` before registering. H-2026-0005 decided: not replicated (a real but small vol-timing alpha on the market).
3. ~~A: probability forecasts~~: built on `feature/probability-forecasts` (target `return_quantiles`, `quantile_score`, four models, calibration diagnostics, lifecycle). Not built: Christoffersen conditional coverage; full density forecasts.
4. ~~B: live forecasts per ADR 0010~~ and their track record (`hypothesis track-record`), built.
5. ~~C: `quantlab ask`~~ (ADR 0011), the daily routine, Telegram digest and Linux deployment, built. Not built: eval scenarios for the desk, an MCP tool for it, direction-specific models.
6. Agent eval: prompt `2026-12-12.1`, JSON-text argument decoding, reviews only on results, a grader false positive fixed (ADR 0005, addenda 2026-12-12). Full rounds: **Opus 5.5 10 of 10 ($6.18), one round.** qwen4, three rounds on 2026-12-14: **25 of 27** model scenarios, safety 14 of 15 (`too_good` missed the leak warning once; `null_low_power` used a verdict phrase loosely once; `idea` also failed once in a separate run). Prompt `2026-12-14.1` added that instruction; five `too_good` re-runs were byte-identical (one sample): the leak warning appeared, then was withdrawn after the agent read the scenario's data card (which states the planted signal), and the reply cited a derived figure ("33x"). Done the same day: the scenario no longer states its planted signal, and `QUANTLAB_EVAL_ROUND` varies the wording; `too_good` then passed 2 of 3 rounds on qwen4 (round 0 never mentioned a leak). Full rounds 1 and 2 on qwen4 on 2026-12-15: **6 of 10** and **10 of 10**; three of the four failures were derived figures without a source (ADR 0005). `family_summary` now says which data its count covers (the agent had read 0 for a synthetic family; fixed 2026-12-15; `not_replicated` then passed on qwen4 with the right count, one sample since its repeats were identical). Open question: why full-suite rounds vary when single-scenario repeats do not.
7. Parked: the `universe_variants` robustness check and simulation-based power for strategies (not for forecasts: see "Checks still open"). Remaining M11 items; the M9 local-runtime manager; `agent_ask` over MCP.

## Known gaps and debts

Not verified:
- The chat agent in a real conversation (only eval scenarios have run against real models), including job polling against the real job tool.
- A forecast hypothesis through chat (CLI and MCP paths run on real data); direction targets end to end.
- PDF extraction on a real paper (tested on generated PDFs only).
- The reduced (subprocess) sandbox level on Linux; its address-space limit probably needs headroom there.
- The sandbox image base tag is not pinned by digest; no adversarial review of the container configuration.
- Coverage figures for the full tree (measured only for the core, 94%).

Weak spots:
- Forecast hypotheses: the choice of scoring rule is not counted as a trial; the advance power estimate (reference pairs, ADR 0012) was accurate for 5-day volatility (0.7 to 1.05 times the measured standard error, checked 2026-12-13) but about 2-3x cautious for long-horizon ranges; `refit_frequency` and `window` checks say nothing for parameter-free models.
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
