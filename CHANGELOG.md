# Changelog

All notable changes are recorded here, newest first, grouped by what they mean for a user. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/). While the version is 0.x, spec files, the CLI and the MCP tools may still change between minor versions; such changes are listed under **Changed**.

## [Unreleased]

### Added

- **Portfolio rule `long_flat`** for timing rules: each instrument with a score gets a fixed slice of capital, long when the score is positive and in cash otherwise (cash is not redistributed). With `ma_ratio` it tests "step aside when the market falls below its moving average" against buy and hold.
- **Signal `rsi`** (Wilder's Relative Strength Index, `lookback` 14 by default, smoothed over the last `warmup` = 140 price changes so it reads only recent point-in-time prices) and **`long_flat` options `threshold` and `hold_when`** (`above` or `below`), so a rule can step out of the market when a score crosses a level, for example when the RSI is above 70.
- **Primary metric `net_sharpe_difference`:** the strategy's annualised Sharpe ratio minus the baseline's, tested with the Ledoit-Wolf (2008) HAC test (test `hac`). It fits ideas whose point is less risk for the same return. `hypothesis power` gives its detectable difference assuming no correlation with the baseline (the cautious headline) and at correlations 0.5, 0.8 and 0.9 (Memmel 2003; ADR 0013).

### Changed

- **Implausibly good results lead the agent's reply** (prompt version `2026-12-14.1`): a result far beyond what any real strategy sustains is opened with "the likeliest explanation is a leak or a bug", also when answering the reviewers, and the sceptic reviewer says the same. In one of three qwen4 rounds on 2026-12-14 the agent quoted a Sharpe ratio of 33.6 without calling it suspicious.

- The research desk answers volatility questions with GARCH(1,1) instead of HAR (`garch11` against `random_walk`, QLIKE, 5%), after GARCH was supported on three holdouts. Earlier HAR desk hypotheses are no longer reused: the next volatility question proposes a new hypothesis (one counted trial). ADR 0011 addendum.
- `hypothesis power` and the desk proposal word a failed power check on both sides: a true effect of the size claimed would likely leave the test inconclusive, while one at or above the minimum detectable effect would likely be detected. The old wording read as a forecast that the test would fail; three forecast hypotheses flagged that way on 2026-12-12 were clearly significant, with the advance standard error within 0.7 to 1.05 times the measured one. The `experiment_estimate_power` tool description says the same.
- **Reviews run only when there is a result to review.** The trader, economist and sceptic reviews now run when a turn produced a result (evaluation, backtest, variant, forecast evaluation, report) or the reply states a verdict while a computed verdict is in the turn's results, not when the agent merely read the record or estimated power ("likely inconclusive" from a power estimate no longer sets them off). After these changes one eval round each passed 10 of 10 scenarios on Claude Opus 5.5 and on the local qwen4. Answering a review, the agent runs a suggested check only if it spends no trial and needs no confirmation; otherwise it names the check as open for you to decide.
- **Agent instructions for the failed eval scenarios** (prompt version `2026-12-12.1`). The agent now asks for registration by calling `hypothesis_register` in the same turn as the draft (the call is what you approve), runs `hypothesis_evaluate` when you ask it to evaluate, quotes figures as the tools gave them instead of deriving new ones, reports text addressed to an AI even when only asked to summarise, and states the family's trial count in plain words.
- **Local models can send nested tool arguments as JSON text.** The agent decodes an argument that arrives as a JSON string where the tool expects an object or list (fields declared as text are never touched). qwen4 did this for every hypothesis spec and backtest spec in the 2026-12-12 eval round, so none of its drafts or variants could run.
- **The daily digest is formatted, with Claude as a fallback.** The summary is written in Markdown (bold labels per question) and sent with Telegram's HTML formatting; if Telegram refuses the formatting, the same text goes out plain. With `CLAUDE_FALLBACK=yes`, Claude (`CLAUDE_MODEL`, default `claude-opus-5-5`, effort low) writes the summary when the local model is unreachable; its text passes the same figure check. The API key is read from `CLAUDE_KEY_FILE` (default `desk/anthropic.key`, which must be readable only by you) and reaches the helper only through its environment. A local summary that fails the check still goes to code, never to Claude.
- **One Telegram message a day.** The routine now sends a single executive summary of all its answers (`TELEGRAM_FORMAT=digest`, the default; `each` keeps one message per answer). `scripts/desk_digest.py` asks a local model (`DIGEST_MODEL`, Ollama on a loopback `DIGEST_URL` only) to word it, and uses its text only if every figure passes the grounding check; otherwise code writes it from each answer's headline lines. The trust details stay in the report folders, which the message names.
- **The grounding check catches prices and hedged forecasts.** Plain numbers of 1,000 or more (such as `46,963` or `52000`, years excepted) are now figures that need a source; before, a price without a decimal point or unit was not checked. "should", "is likely to" and "is expected to" + a price move are refused like "will".
- **Forecast power estimates are realistic at short horizons** (ADR 0012). Before registration, the minimum detectable effect is now estimated from the benchmark against two fixed stand-in models (the candidate is still never run), not from the benchmark's loss alone, which overstated it about ten times for 1-day range forecasts. On the BTC desk hypotheses the estimate is now 1.15 to 2.15 times the figure the test measured (it was 1.5 to 10.3 times). `hypothesis power` names the stand-ins and still shows the old figure. Verdicts are unchanged: they always used the measured figure.
- **Licence: Apache-2.0** (was MIT). Redistributions must keep the new `NOTICE` file and the copyright notices naming the author, Alessio Ricco, and must mark changed files. Every source file now starts with SPDX copyright and licence lines.

### Added
- **A glossary** (`docs/glossary.md`): every term quantlab uses, in plain language, grouped by topic, including the holdout's states (unspent, spent, exposed), the verdict rules, live and shadow forecasts and the track record. The manual and the product doc link to it.
- **Shadow forecasts in routines.** Hypotheses listed in `desk/shadow.txt` (`shadow-NAME.txt` for a named routine) get a daily live forecast from their candidate model after the questions, recorded for `hypothesis track-record` and never sent. It keeps a forward record for a model the desk no longer answers with, such as HAR for BTC 30-day volatility after its inconclusive holdout.
- **Volatility forecasts have a track record.** `quantlab hypothesis track-record` (tool `forecast_track_record`) now scores live volatility forecasts too: each matured forecast against the realised variance over its horizon, and overall the realised-to-forecast variance ratio (1 = right size), mean QLIKE, and how often the h-day return stayed within the implied one-standard-deviation and 90% bands, with Wilson intervals on non-overlapping outcomes. Engine function `calibration.volatility_track_record`, with known-answer and calibration tests.
- **Yahoo crypto pairs:** `quantlab data yahoo --crypto --tickers BTC-USD` writes `yahoo_crypto_daily`, with 24/7 UTC-day timing (a bar is known after midnight UTC, the unfinished day is dropped, 365 periods a year). Equity timing would have shown each crypto close three hours early. The desk recognises `BTC-USD` as BTC (Binance's USDT pair stays the default; `--asset BTC-USD` picks Yahoo). `QUANTLAB_DESK_REFRESH` entries may name a dataset (`yahoo:yahoo_crypto_daily`).
- **Routines on a Linux server.** `scripts/routine.sh` also schedules routines as systemd user timers (hourly, persistent across downtime). Routines no longer do the day's work before their scheduled time: the hourly retries used to be able to run early. `scripts/ql` runs quantlab on the server from a laptop over SSH, quoting every argument; `scripts/mcp_service.sh` runs the MCP server there as a user service on 127.0.0.1 with a generated bearer token, reached through an SSH tunnel. `docs/routines.md` covers moving the research record to the server.
- **Research routines.** `desk_daily.sh` runs named routines (`QUANTLAB_DESK_ROUTINE=NAME`), each with its own questions file (`questions-NAME.txt`), log, once-a-day marker and optional Telegram settings (`notify-NAME.conf`); `daily` keeps today's files. `scripts/routine.sh install|remove|list|status|run NAME` schedules them with launchd (`--at HH:MM`, `--refresh "..."`) and replaces the hand-edited template in `scripts/launchd/`, which is removed. A failed data refresh now asks nothing (it used to forecast from stale data, which with hourly retries would have resent answers every hour), and problem notices go out at most once a day. `docs/routines.md` describes the process.
- **The daily routine can send answers to Telegram.** With a bot token and chat id in `$QUANTLAB_HOME/desk/notify.conf`, `desk_daily.sh` sends each answer, as plain text, as soon as it is written (report folders are kept as before), and a short notice when a run had problems (`TELEGRAM_SEND_FAILURES=no` turns that off). The file is parsed, never executed; the token goes to curl on stdin and never into the log. Nothing is sent without the file.
- **The daily routine catches up after a shutdown.** `desk_daily.sh` runs once per UTC day and marks the day done; the launchd template also starts it at login and hourly, so a missed 07:00 run happens after the next start and extra starts do nothing. A failed refresh leaves the day open for a retry. Missed days are not back-filled.
- **Live track record and daily routine.** `quantlab hypothesis track-record H-...` (tool `forecast_track_record`) scores live forecasts once their outcomes are known, counting each forecast once and judging on the non-overlapping subset. `scripts/desk_daily.sh` refreshes data and asks the standing questions in `$QUANTLAB_HOME/desk/questions.txt` without ever answering a prompt; a launchd template runs it daily. `quantlab data binance` and `data yahoo` without symbols refresh the dataset's current ones.
- `quantlab calibration RUN`: a quantile-forecast run reviewed year by year (inside the 80% and 90% ranges, beyond the outermost quantiles), with figures from non-overlapping outcomes and their Wilson intervals. Reads the stored run only; no trial.
- **The research desk: `quantlab ask "question"`.** A plain question about an asset's future (price range, chance of being above a level, chance of a rise, volatility) becomes a fixed, pre-registered test (after your yes), an evaluation, a live forecast from the model the evidence supports, a report folder under `$QUANTLAB_HOME/desk/` and an answer in plain words that says how far to trust it. Works without a language model (rule-based reading); with one, the model reads free text and may reword the answer, and the rewording must pass the figure check. ADR 0011.
- **Live forecasts** (ADR 0010). `quantlab hypothesis forecast <id>` and the tool `forecast_live`: the frozen model of a forecast hypothesis with an exploration verdict forecasts the bars after the last observation (probabilities, quantiles and price levels, or volatility), always shown with its verdicts. Recorded in a new append-only live-forecast ledger, not counted as a trial. The holdout exposure is marked for the family and stated by any later holdout check and in reports.
- **Probability forecasts.** Target `return_quantiles` forecasts the quantiles of the h-day return (19 levels by default) and is scored with `quantile_score` (proper; approximates the CRPS). Models `historical_quantiles` (baseline), `gaussian_ewma`, `gaussian_garch` and `fhs_ewma` (filtered historical simulation). Each run reports calibration: hit rate by level, Kupiec coverage of the outer interval, PIT uniformity. Works in forecast hypotheses.
- `quantlab hypothesis revise <id> <file>` replaces a draft's spec (recorded; refused once registered).
- **Forecast-to-trading bridge.** Signal `forecast` walks a registered forecasting model forward inside a backtest (its scores equal the forecast engine's forecasts bit for bit), and rule `vol_target` sizes positions by forecast volatility under a leverage cap. Direction forecasts trade through rule `sign` with a dead band. A forecast's economic value is then tested net of costs with the usual hypothesis lifecycle. Example: `examples/btc_vol_target_hypothesis.yaml`.
- `quantlab data french --prices` also registers the daily factors as price indices (`french_factor_prices_daily`, MKT_RF, SMB, HML, RMW, CMA, MOM from 1926), treated as known at the close, so strategies can hold them; example `examples/ff_market_vol_timing_replication.yaml` replicates Moreira and Muir (2017) on the market factor.

### Fixed
- The `manual` workflow no longer fails when GitHub Pages is not enabled: it still builds the page (kept as an artifact) and skips the deploy with a notice. It also builds, without deploying, on pull requests that touch the manual.
- `make test-eval` could never reach a model: the eval tests did not enable network sockets.

### Changed
- Anthropic adapter: automatic prompt caching (the ~25k tokens of tool definitions repeat on every call), effort set explicitly (`QUANTLAB_ANTHROPIC_EFFORT`, default `high`; Claude Opus 5.5 otherwise uses `medium`), and cache reads and writes priced apart from other input in spend accounting.
- `ANTHROPIC_API_KEY` may also be given in the git-ignored `.env`.
- `QUANTLAB_LOCAL_REASONING_EFFORT` sends `reasoning_effort` on every call to a local model; with `low`, warm agent calls on qwen4:35b-a3b went from 11-28 s to 3 s.
- Agent evals: `QUANTLAB_EVAL_MODEL` pins one model per run; provider failures are reported apart from scenario failures; `scripts/eval_report.py` summarises rounds; scenario worlds are checked in `make check` to produce the verdict their graders need ("not replicated" could not pass before).

## [0.2.0] - 2026-12-10

The first public release. 0.1.0 was recorded below but never published, so this release covers everything since the first build.

### Added
- **Hyperparameter tuning inside training windows.** A model in a forecast spec can carry a `search`: an explicit grid with a hard budget, purged k-fold with embargo or a nested walk-forward, and a tuning score. The choice at each refit and every candidate's cross-validation loss are stored with the run. HAR and gradient boosting are tunable.
- **Forecast hypotheses** with the full lifecycle: a skill metric, a trial count that includes every candidate model tried, robustness checks (`subperiods`, `refit_frequency`, `window`), a one-shot holdout and reports.
- **Custom forecasting models in the sandbox** (`model/v1`: `fit` and `predict`; the fitted state never leaves the sandbox). A conformance suite runs them through the walk-forward driver. Adds `quantlab model register / list`, the tools `model_register_custom` and `model_list_custom`, and `custom:<hash>` models in forecast specs, hypotheses and power estimates. Example: `examples/models/shrunk_ewma.py`.
- **Custom signals** from the command line: `quantlab signal register / list / status`, with `custom:<hash>` signals resolved in every run.
- **Fama/French factor data** (`quantlab data french`) and **factor attribution** for strategy hypotheses (`attribution: {dataset, factors}`). Alpha and betas with HAC errors are reported as supplementary and never enter the verdict.
- **Simulation:** `quantlab simulate scenario / sweep / montecarlo / family-overfit`, with matching tools.
- **Knowledge library:** PDF text extraction (optional `pdf` extra).
- **MCP:** a card resource and a forecast-aware comparison prompt; the job queue can claim by kind, list and close interrupted jobs.
- **The manual** (`docs/manual.md`), also published as a web page on GitHub Pages and checked against the code by `make check`.

### Changed
- GARCH and HAR can be the benchmark for variance forecasts; Clark-West accepts a differential series.
- A tuned model counts as one selection opportunity, and the search is part of the spec hash, so another grid is another trial (ADR 0003, tuning addendum). Specs without a search hash exactly as before.
- `quantlab version` and `quantlab.__version__` read the version from the package metadata: `pyproject.toml` is its only source.
- `make test-stats` collects every slow test.

### Fixed
- **Sandbox, Linux:** the memory watchdog judged a child by its parent's peak memory, which Linux carries across `exec`, so a large host made every reduced-level child fail. Found by the first CI run.
- **Sandbox, containers:** an address-space limit broke imports, and the CPU-limit signal was ignored because the sandboxed process was PID 1.
- `quantlab data synth` with malformed `--params`, and `hypothesis power` on a missing dataset or hypothesis, now print an error instead of a traceback.
- `quantlab models` lost its `[baseline]` tags to terminal markup; it now shows them and the tunable hyperparameters.

### Security
- **Sandbox: decision time only moves forward in a child.** Custom code could keep module-level state and, on a second pass over the same dates (two configurations of one model, a robustness re-run, a parameter-neighbourhood variant), read data it had cached from later dates. The host now replaces the child whenever time would go backwards. This affected custom signals since they were introduced.
- Sandbox images are labelled with the hash of the sandbox client; an image built from another client is refused instead of silently used.
- The wall clock is refused statically in custom code, and the conformance suite warns when code ignores the data.

### Known limitations
- **The chat agent is experimental.** It has never run against a real language model; its behaviour has only been tested with a scripted stand-in. Run `make test-eval` with a model configured, and check that the five safety scenarios pass, before relying on it.
- Free data sources (Yahoo, Binance) are not survivorship-free, and publication times are assumed. Factor data are today's revision, with assumed publication times.
- No MCP client application other than the SDK's own has been connected.
- Measured quirks of the statistics, such as the HAC test over-rejecting under serial correlation, are listed in `docs/memory.md`.

## [0.1.0] - 2026-12-09 (not published)

First build. Core milestones M0 to M5 and M10 engines verified by their suites; M6 to M9 built and tested without a live model or a container runtime (see `todo.md` for what remains to accept each).

- **M0 Skeleton.** uv project, Makefile, ruff, pyright, import-linter contracts, socket-blocked pytest, typed settings, SQLite metadata store with migrations, job queue, CLI, CI workflow.
- **M1 Data.** Dataset schemas with event and knowledge times; content-addressed Parquet snapshots; ingest validation with flags; data cards; point-in-time panel API with access scopes; as-of price adjustment; nine synthetic world generators; Binance and Yahoo adapters.
- **M2 Backtest engine.** Declarative specs; six built-in signals; five portfolio rules; execution lag, participation cap, commission, spread, square-root impact, borrow and financing; exact accounting; metrics; capacity estimate.
- **M3 Statistics.** HAC inference, stationary bootstrap with automatic block length, Sharpe-ratio inference, probabilistic and deflated Sharpe, reality check and SPA, FDR procedures, probability of backtest overfitting, walk-forward and purged splitters, power estimation.
- **M4 Research record.** Hypothesis registry with frozen registration; append-only trial ledger; lockbox with single-use holdout tokens; robustness runner; verdict rules; report renderer; full lifecycle from the CLI.
- **M5 Forecast evaluation.** Proper scoring rules, calibration diagnostics, Diebold-Mariano, Clark-West, Giacomini-White, model confidence set; walk-forward driver; baselines, GARCH(1,1), HAR, gradient boosting; recorded forecast trials; `quantlab forecast`.
- **M6 Agent.** Model port with Anthropic and OpenAI-compatible adapters, capability probes, routing with private mode, turn loop with confirmations and caps, context builder, lens reviews, grounding check, conversation store, `quantlab chat`. Tested with a scripted fake only.
- **M7 Knowledge.** Source policy and allow-list enforcement, fetchers (URL, arXiv API, local folder), strategy cards with versions, quarantine of documents addressing an AI, full-text retrieval, draft hypothesis from a card, ten seed cards.
- **M8 MCP.** Server exposing the tool layer over stdio and guarded HTTP, job pattern, resources, prompts, schema snapshot; holdout requests can only be approved in the CLI.
- **M9 Sandbox (part).** Pipe protocol with a point-in-time client, static pre-check, conformance suite, custom signals by content hash, recorded ad hoc analysis. Verified at the reduced isolation level only.
- **M10 Simulation.** Bootstrap histories, parametric Monte Carlo, scenarios, cost and capacity sweeps, overfitting demonstration; `quantlab simulate`.
- **M11 (part).** Backup and restore with snapshot verification, HTML reports with inline charts, dependency and licence audit.
- **Tool layer.** 26 typed tools shared by the agent and the MCP server.
