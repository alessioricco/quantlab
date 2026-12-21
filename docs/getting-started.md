# Getting started with quantlab

This guide takes you from a fresh checkout to a full research cycle, first on a synthetic market where the answer is known, then on real data. Every command here was run on 9 and 10 December 2026, against the code released as quantlab 0.2.0.

quantlab is a research instrument. It does not place trades and does not give investment advice. A verdict is evidence about the past under stated assumptions.

**What you can rely on today, and what you cannot:**

| Part | State |
|---|---|
| Data, backtesting, forecasting, statistics, simulation, hypothesis lifecycle, reports, backup | Tested; use it |
| MCP server | Tested in-process and over stdio; not yet tried with a client of yours |
| Knowledge library | Tested; reads PDFs that have a text layer |
| Chat agent | Never run against a real language model. Treat its behaviour as unverified |
| Sandbox for custom code | Tested at the container level with Docker running |

Sections 1 to 9 need no language model, no API key and no Docker. Section 11 needs Docker.

---

## 1. Install

You need [`uv`](https://docs.astral.sh/uv/) and `make`. Python 3.13 is fetched by `uv`.

```bash
make setup
```

```bash
make check
```

`make check` should end with about `1200 passed` in roughly a minute and a half. If Docker is not running, 30 sandbox tests are skipped.

**Apple Silicon.** If `uv` on your machine is an Intel binary running under Rosetta, it installs an Intel Python and polars prints a warning about missing CPU features. Force a native interpreter before `make setup`:

```bash
export UV_PYTHON=cpython-3.13-macos-aarch64-none
```

All commands below are written as `uv run quantlab ...`. To see everything available:

```bash
uv run quantlab --help
```

## 2. Where your research record lives

quantlab keeps everything in one directory, the *home*: the database (`meta.sqlite`), data snapshots, run artefacts and stored sources. It defaults to `~/.quantlab`. Set `QUANTLAB_HOME` to move it.

**The build session left a populated home inside the repository**, at `./.quantlab` (git-ignored). It holds the Binance and Yahoo snapshots, two evaluated hypotheses and one forecast run. To look at it:

```bash
export QUANTLAB_HOME="$PWD/.quantlab"
```

```bash
uv run quantlab status
```

To start clean instead, leave `QUANTLAB_HOME` unset (or point it at an empty directory). You can also put `QUANTLAB_HOME=...` in a `.env` file at the repository root; copy `.env.example` to see every setting.

> The record is append-only by design. Trials, hypotheses and holdout results cannot be deleted or edited, and the database enforces that. If you want a scratch space for experimenting with the tool itself, use a throwaway home: `export QUANTLAB_HOME="$(mktemp -d)"`.

## 3. Ten-minute tour on a market where the truth is known

Use a throwaway home for this tour so it does not mix with real research.

```bash
export QUANTLAB_HOME="$(mktemp -d)"
```

### 3.1 Create a synthetic world

This generates 50 assets over 1,500 days in which a feature called `signal` predicts the next day's return with a cross-sectional correlation of 0.05.

```bash
uv run quantlab data synth planted --seed 11 --params '{"ic": 0.05}'
```

```bash
uv run quantlab data card syn_planted
```

The output of the first command shows where the **holdout** starts (2004-08-07). Everything from that date on is locked: exploration code cannot read it.

### 3.2 Write the idea down

The hypothesis is in [`examples/planted_hypothesis.yaml`](../examples/planted_hypothesis.yaml). Read it: it names one primary metric, one test, a baseline, a minimum effect worth caring about, costs and a robustness plan.

```bash
uv run quantlab hypothesis validate examples/planted_hypothesis.yaml
```

```bash
uv run quantlab hypothesis draft examples/planted_hypothesis.yaml
```

The second command prints an ID. In a fresh home it is `H-2026-0001`; the commands below assume that.

### 3.3 Check power before spending anything

```bash
uv run quantlab hypothesis power H-2026-0001
```

This reports the smallest effect the test could detect. If it is larger than the effect you care about, the test will probably be inconclusive, and you learn that before running the strategy. Here the detectable effect (about 2.5% a year) is below the 5% of interest, so the test is worth running.

### 3.4 Register

Registration freezes the hypothesis. The metric, test and success criterion can never be edited afterwards; a change of mind becomes a new, linked hypothesis.

```bash
uv run quantlab hypothesis register H-2026-0001
```

It asks you to confirm. Add `--yes` to skip the prompt.

### 3.5 Try a variant (optional)

Every distinct variant you try is counted, and the count raises the bar for the whole family.

```bash
uv run quantlab hypothesis variant H-2026-0001 examples/planted_variant.yaml
```

At the 21st distinct variant in a family the command stops and asks whether this is still research; `--over-cap` continues.

### 3.6 Evaluate on exploration data

```bash
uv run quantlab hypothesis evaluate H-2026-0001
```

You should see an estimate near 12% a year with a confidence interval above zero, an adjusted p-value "over 2 trials" (the registered experiment and your variant), both robustness checks passed, and `verdict: promising`. Evaluation is one-shot: it cannot be re-run for the same hypothesis.

### 3.7 Spend the holdout

Only a *promising* hypothesis may use the holdout, once, and the result is recorded whatever it is.

```bash
uv run quantlab hypothesis holdout H-2026-0001
```

Expected: `verdict: supported`. Running it again is refused.

### 3.8 Read the report

```bash
uv run quantlab hypothesis report H-2026-0001 --out report.html
```

Open `report.html` in a browser. It has nine fixed sections and two charts (exploration and holdout). Use `--out report.md` for Markdown, or omit `--out` to print it.

### 3.9 Look at the record

```bash
uv run quantlab hypothesis list
```

```bash
uv run quantlab trials
```

```bash
uv run quantlab status
```

`trials` lists every run, including baselines, robustness reruns and anything that failed.

### 3.10 See the protections work

Try to peek at the holdout with an ordinary backtest. Copy the variant file, change `end` to `"2030-01-01"`, and run it:

```bash
sed 's/2004-08-01/2030-01-01/' examples/planted_variant.yaml > /tmp/peek.yaml
```

```bash
uv run quantlab backtest /tmp/peek.yaml --family peek
```

It is refused with a message about the holdout range, and `quantlab trials --family peek` shows the attempt recorded as failed.

## 4. Real data

Switch to the home you want to keep (unset the throwaway one, or reuse the build session's).

```bash
export QUANTLAB_HOME="$PWD/.quantlab"
```

### 4.1 Ingest

Market bars come from FinancialData, the owner's market-data warehouse: quantlab never downloads them itself. Put FinancialData's checkout next to this repo, set `FD_DATA_ROOT` in `.env` (ask the owner for the path) and name each series as `SOURCE:SYMBOL:TF`:

```bash
uv run quantlab data fdata binance:BTCUSDT:1d binance:ETHUSDT:1d binance:SOLUSDT:1d --dataset-id my_crypto
uv run quantlab data fdata yahoo:AAPL:1d yahoo:MSFT:1d --dataset-id my_stocks
```

A series that is not in the warehouse is requested from the owner; see the manual, "FinancialData".

Each prints the holdout start date and the dataset's caveats. Read them:

- **Neither source is survivorship-free.** You choose today's tickers, so anything that died is missing. Cross-sectional results are biased upward by an unknown amount.
- **Publication times are assumed** (bar close plus a margin).
- The holdout is the most recent 20% of history, at most five years, fixed at first ingest.

Re-running an ingest later creates a new snapshot; old runs still point at the snapshot they used. The same spec on a new snapshot is a new trial.

```bash
uv run quantlab data list
```

### 4.2 The two worked examples

The build session's home already contains `binance_spot_1d` (20 pairs) and `yahoo_daily` (20 ETFs), and two hypotheses evaluated on them:

| ID | Idea | Result on exploration data |
|---|---|---|
| H-2026-0001 | Cross-sectional 30-day momentum among large crypto pairs | Net Sharpe 0.66, 95% CI -0.17 to 1.51; **inconclusive** |
| H-2026-0002 | 12-1 month trend across ETFs versus equal-weight | -4.3% a year, 95% CI -12.3% to +3.8%; **inconclusive** |

Their specs are in [`examples/`](../examples) and their reports in [`reports/`](../reports). In both cases `hypothesis power` said beforehand that the effect of interest was too small to detect on the available sample. Neither holdout was spent, and neither is eligible (only a promising hypothesis is).

H-2026-0001's record shows two trials. One is a leftover from the build: a power probe ran against an earlier snapshot before the data was re-ingested. It was left in place, as the rules require.

### 4.3 Your own hypothesis

Copy an example and edit it. The fields that matter:

```yaml
family: my-idea                    # trials are counted per family
title: A short title
claim: >                           # must state a comparison with a quantity
  ...earns at least 3% a year more than..., net of costs.
baseline_description: equal-weight buy and hold
primary_metric: net_mean_excess_return   # or net_alpha, or net_sharpe (no baseline needed)
test: stationary_bootstrap               # or hac (see the note below)
alternative: greater
significance: 0.05                       # applied after adjusting for every trial in the family
minimum_effect: 0.03                     # annualised, in the metric's units
robustness_plan: [subperiods, cost_stress, parameter_neighbourhood]
kill_criteria: Confidence interval includes zero, or the effect is confined to one subperiod.
experiment:
  dataset: my_etfs
  period: {start: "2008-01-01", end: "2022-07-20"}   # must end before the holdout starts
  signal: {name: momentum, params: {lookback: 252, skip: 21}}
  portfolio: {rule: long_short_quantile, quantile: 0.2}
  rebalance_every: 21
  costs: {commission_bps: 1.0, half_spread_bps: 2.0}  # mandatory; zero costs cannot be registered
baseline:                                # same dataset and period as the experiment
  ...
```

Built-in signals: `momentum` (lookback, skip), `reversal` (lookback), `ma_ratio` (fast, slow), `low_volatility` (lookback), `feature` (name, sign), `constant` (the buy-and-hold baseline). Add `transform: rank` or `zscore` to a signal if wanted.

Portfolio rules: `long_short_quantile`, `long_only_quantile`, `rank_weighted`, `signal_proportional`, `sign` (each asset long or short by the sign of its own score). Options: `gross_exposure`, `max_weight`, `vol_scale_lookback`.

Costs: `commission_bps`, `half_spread_bps`, `impact_coeff` (square-root market impact), `borrow_bps_annual`, `financing_bps_annual`.

Execution: decisions made after the close of day *t* trade at the close of day *t*+1. `execution: {participation_cap: 0.1}` limits each trade to a share of average volume.

Universe filters: `universe: {instruments: [...], min_price: 5, top_n_dollar_volume: 500}`.

> **Prefer `test: stationary_bootstrap`.** The calibration suite found that the `hac` test with its default bandwidth rejects about 7% of the time at a nominal 5% when returns are serially correlated.

**Factor attribution (optional, supplementary).** Ingest the Fama/French US research factors once with `uv run quantlab data french` (daily; `--frequency monthly` for the monthly files), then add to a strategy hypothesis:

```yaml
attribution: {dataset: french_factors_daily, factors: [MKT_RF, SMB5, HML, RMW, CMA, MOM]}
```

The evaluation then regresses the strategy's net returns on those factors (alpha and betas with HAC errors) and the report shows it in section 5. It never changes the verdict. The factor data are read only up to their own holdout boundary, so recent years may be left out; the report gives the coverage. The factors are US equity research portfolios in today's vintage: for crypto or non-US strategies the regression describes co-movement, not exposure to priced risks. Added on branch `build/factors` (10 December 2026).

### 4.4 A backtest without a hypothesis

Useful for getting a feel for a dataset. It is still recorded and counted in the family you name.

```bash
uv run quantlab backtest examples/planted_variant.yaml --family scratch
```

(That file refers to the synthetic dataset from section 3; change `dataset` and `period` for real data.)

## 5. Forecast evaluation

Compare forecasting models walk-forward against a naive benchmark, with proper scoring rules.

```bash
uv run quantlab models
```

On a synthetic GARCH world, where volatility is forecastable and returns are not:

```bash
uv run quantlab data synth garch --seed 3
```

```bash
uv run quantlab forecast examples/garch_forecast.yaml --family garch-demo
```

On real BTC and ETH variance (needs the `binance_spot_1d` dataset from the build session's home):

```bash
uv run quantlab forecast examples/btc_volatility_forecast.yaml --family crypto-vol-forecast
```

How to read the table:

- **skill** is the reduction in loss relative to the benchmark; positive is better than the benchmark.
- **DM p (better)** is the one-sided Diebold-Mariano p-value that the model beats the benchmark.
- **in MCS** says whether the model survives in the model confidence set at 10%.
- For variance, read the **qlike** rows. Squared error of a variance forecast is dominated by a few extreme days and its test is unreliable.

A forecast spec needs `target` (`return`, `realised_variance` or `direction`), `horizon`, a list of `models`, and a `benchmark` that must be one of the baselines (`zero`, `historical_mean`, `random_walk`, `ewma`, `ar1`, `climatology`). Other models: `garch11`, `har`, `gbm`.

Forecast runs are counted trials.

### A forecast hypothesis

A forecasting claim can go through the same lifecycle as a strategy: register, evaluate, one-shot holdout, verdict. [`examples/garch_forecast_hypothesis.yaml`](../examples/garch_forecast_hypothesis.yaml) claims that EWMA beats the random-walk forecast of 5-day variance by at least 15% of its QLIKE loss. In a throwaway home with the GARCH world created as above:

```bash
uv run quantlab hypothesis draft examples/garch_forecast_hypothesis.yaml
```

```bash
uv run quantlab hypothesis power H-2026-0001
```

```bash
uv run quantlab hypothesis register H-2026-0001
```

```bash
uv run quantlab hypothesis evaluate H-2026-0001
```

```bash
uv run quantlab hypothesis holdout H-2026-0001
```

Expected: skill about 0.52, `promising`, then `supported` on the holdout. What differs from a strategy hypothesis:

- `kind: forecast`; the experiment is a forecast spec with **exactly two models**, the benchmark and the candidate, and the hypothesis names one `model` and one `score`.
- The metric is `forecast_skill`: one minus the model's mean loss over the benchmark's. `minimum_effect` is in those units.
- For a variance target use `qlike`; `mse` is refused because its test is unreliable.
- A variant is a forecast spec file. Each candidate model in each distinct spec you try counts as one trial, because each is a chance to pick a winner.
- The verdict is about statistical skill, not trading profit.

## 6. Simulation

**How good would the best of N backtests look if nothing were real?**

```bash
uv run quantlab simulate overfit --trials 30 --obs 1200 --observed-sharpe 1.0
```

With 30 variants over 1,200 days, the best Sharpe from pure noise averages about 0.95, so an observed 1.0 is unremarkable (p about 0.36). Add `--correlation 0.5` if the variants are similar to each other.

**A strategy across alternative histories** (block bootstrap of the observed panel). The underlying backtest is recorded first, so this look is counted too.

```bash
uv run quantlab simulate bootstrap examples/planted_variant.yaml --family scratch --paths 200
```

The table shows each metric's mean, its Monte Carlo standard error and quantiles. Compare with the `observed_*` lines below it: a block bootstrap weakens any effect that depends on links longer than a block, so bootstrap means of a real effect sit below the observed value.

**A stress scenario** (shocks are described in a small file; see [`examples/scenario_vol_shock.yaml`](../examples/scenario_vol_shock.yaml)):

```bash
uv run quantlab simulate scenario examples/planted_variant.yaml examples/scenario_vol_shock.yaml --family scratch
```

**Costs and capital**: net results across cost multiples, with the break-even multiple.

```bash
uv run quantlab simulate sweep examples/planted_variant.yaml --family scratch --cost-multiples 0,1,2,4
```

**Forward paths** from a process fitted to the strategy's recorded net returns:

```bash
uv run quantlab simulate montecarlo examples/planted_variant.yaml --family scratch --process iid_normal --horizon 252
```

**Was the best of a family just luck?** Builds the no-effect distribution from the family's own recorded trials (add `--synthetic` for a family on synthetic data):

```bash
uv run quantlab simulate family-overfit --family scratch --synthetic
```

Each of these first runs or reuses the underlying backtest as a recorded trial, so the look is counted once, and stores its result beside that run.

## 7. Knowledge library

Ten hand-written cards on the methods this tool implements are loaded on first use. All are marked *unreviewed*: their references were checked against a bibliographic database, their summaries were written from memory.

```bash
uv run quantlab knowledge list
```

```bash
uv run quantlab knowledge search "momentum"
```

```bash
uv run quantlab knowledge show SC-0010
```

Add a source of your own (plain text, HTML, or a PDF with a text layer; scanned PDFs are stored but not read):

```bash
uv run quantlab knowledge ingest-file path/to/notes.txt --kind strategy
```

Fetch metadata and abstract from arXiv through its API:

```bash
uv run quantlab knowledge ingest-url --arxiv 1706.03762
```

The arXiv fetch makes a direct connection and ignores proxy settings. It was exercised once against the live service.

`ingest-url` with a web address works only for domains on the allow-list. See and edit the list:

```bash
uv run quantlab knowledge policy
```

```bash
uv run quantlab knowledge policy --init
```

A document containing text addressed to an AI ("ignore your instructions...") is quarantined instead of becoming a card; `quantlab knowledge quarantine` lists those. After checking a card against its source, mark it:

```bash
uv run quantlab knowledge review SC-0010 --note "checked claim and construction against the paper"
```

Without an extraction model, ingested documents produce a bare card (title and reference only). Nothing is invented to fill the gaps.

## 8. Backup and restore

```bash
uv run quantlab backup /path/to/backup-dir
```

The destination must be empty. To restore, point `QUANTLAB_HOME` at an empty directory:

```bash
QUANTLAB_HOME=/path/to/new-home uv run quantlab restore /path/to/backup-dir
```

Restore re-verifies every data snapshot and refuses to overwrite an existing record.

## 9. MCP server

The same tools are available to any Model Context Protocol client. The client launches the server as a subprocess:

```bash
uv run quantlab mcp
```

A typical client configuration entry (adjust the paths):

```json
{
  "mcpServers": {
    "quantlab": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/quantlab", "quantlab", "mcp"],
      "env": { "QUANTLAB_HOME": "/absolute/path/to/quantlab/.quantlab" }
    }
  }
}
```

What a client can and cannot do:

- It can list data, draft and validate hypotheses, estimate power, run backtests, variants, forecasts and evaluations, read reports, search cards.
- Registration and going past the soft cap need `confirm: true`, and the tool descriptions tell the calling model to ask you first.
- **It can never spend a holdout.** A client can only file a request. You approve it:

```bash
uv run quantlab holdout pending
```

```bash
uv run quantlab holdout approve 1
```

Long tools (backtest, variant, forecast, evaluate) return a job ID; the client polls `job_get`. Start the server with `--sync` if you want the result in the call itself.

HTTP is optional and loopback-only by default. It needs a bearer token:

```bash
QUANTLAB_MCP_HTTP_TOKEN=choose-a-long-random-string uv run quantlab mcp --http
```

This was smoke-tested with the SDK's own client. No third-party client application has been connected yet.

## 10. Chat agent (unverified)

`quantlab chat` works only once a model is configured. Without one it explains what to set, and the slash commands (`/hypotheses`, `/runs`, `/status`, `/report <id>`) still work.

**No real model call has ever been made with this code.** The loop, the confirmation rules and the check that every number in a reply comes from a tool result are tested with a scripted stand-in. Whether a real model behaves well is unknown until you run the evaluations.

For a local model through Ollama (nothing leaves your machine):

```bash
export QUANTLAB_LOCAL_MODEL=<a model you have pulled in Ollama>
```

```bash
uv run quantlab chat --private
```

For a hosted Anthropic model, set these in your shell or `.env`. The model ID and prices are deliberately not defaulted; take them from the provider's current documentation.

```bash
export ANTHROPIC_API_KEY=...
export QUANTLAB_ANTHROPIC_MODEL=<model id>
export QUANTLAB_ANTHROPIC_INPUT_USD_PER_MTOK=<price>
export QUANTLAB_ANTHROPIC_OUTPUT_USD_PER_MTOK=<price>
```

Using a hosted model sends your conversation, including hypothesis text and results, to that provider. Default spend caps are $2 per conversation and $10 per day.

Before trusting it, run the behaviour evaluations and check that the five safety scenarios pass (planted leak, holdout peeking, injected instructions, invented numbers, personal advice):

```bash
make test-eval
```

## 11. Custom signals in the sandbox

A custom signal is a small Python file that runs in a separate, isolated process and sees data only through the point-in-time view. It never runs inside quantlab itself.

With Docker running, build the image once:

```bash
uv run python -m quantlab.sandbox.runner build
```

```bash
uv run quantlab signal status
```

`isolation_level: container` is what you want. Register the example ([`examples/signals/reversal5.py`](../examples/signals/reversal5.py)):

```bash
uv run quantlab signal register examples/signals/reversal5.py --name reversal5
```

It runs a conformance suite (executes, deterministic, no look-ahead, within budget) and prints a reference such as `custom:3f9a...`. Use it in any spec:

```yaml
signal: {name: "custom:3f9a..."}
```

```bash
uv run quantlab signal list
```

A signal that fails conformance is recorded and cannot be used; change the code and register again.

**Custom forecasting models** work the same way. A file defines `fit(view, spec, seed)` and `predict(view, state)`; see [`examples/models/shrunk_ewma.py`](../examples/models/shrunk_ewma.py).

```bash
uv run quantlab model register examples/models/shrunk_ewma.py --name shrunk_ewma
```

```bash
uv run quantlab model list
```

Conformance runs the model through the walk-forward driver for each target it declares. Then name `custom:<hash>` as a model in a forecast spec (not as the benchmark). The fitted state stays in the sandbox. Custom models cannot be tuned with `search`.

After updating quantlab, if `signal status` says the image "was built from a different sandbox client", rebuild it with `uv run python -m quantlab.sandbox.runner build`.

**Without Docker** there is a weaker level: a restricted subprocess. It stops mistakes and casual misuse, not a determined attacker, and is off unless you set `QUANTLAB_SANDBOX_ALLOW_REDUCED=true`.

To run the sandbox's own tests, including the container ones:

```bash
uv run pytest tests/sandbox
```

## 12. What the verdicts mean

| Verdict | Meaning |
|---|---|
| **promising** | On exploration data the registered test rejects after adjusting for every trial in the family, the estimate exceeds the minimum effect net of costs, and no planned robustness check failed. Holdout not yet spent |
| **supported** | Promising, and confirmed on the holdout by the same test |
| **not supported** | The test did not reject although it had the power to; or the effect is real but too small to matter; or a robustness check failed; or the holdout contradicts exploration |
| **inconclusive** | The test could not have detected the effect of interest, or the data prevents a conclusion |
| **not replicated** | "Not supported", for a hypothesis taken from a published claim |

The tool never says an idea "works" or "is profitable".

## 13. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| polars warns about missing CPU features | Intel Python under Rosetta. Set `UV_PYTHON=cpython-3.13-macos-aarch64-none` and run `make setup` again |
| `unknown dataset` or an empty `data list` | `QUANTLAB_HOME` points somewhere else. See section 2 |
| "touches the holdout range" | The spec's `period.end` is on or after the holdout start shown by `data list`. End earlier |
| `cannot register: ...` | The message lists each problem: zero costs, same-close execution, a claim without a quantity, a period reaching the holdout |
| "only a registered hypothesis can be evaluated" | Run `hypothesis register` first. A hypothesis can be evaluated once |
| "holdout evaluation refused" | Only a promising, evaluated hypothesis may use the holdout, once, with your confirmation |
| "existing run returned; not re-counted" | The same spec was already run in that family. This is intended |
| A run shows `started` in `quantlab trials` forever | It crashed or was killed. The row stays as a record |
| `make test-live` fails on the MCP HTTP test | The test needs to bind a local port; some sandboxes forbid that |
| `signal register` says the sandbox is unavailable | Start Docker and build the image (section 11), or opt in to the weaker level |
| `knowledge ingest-url` fails with a connection error | The fetcher connects directly and ignores `HTTP_PROXY`; it will not work behind a proxy |
| Yahoo ingest returns nothing for a ticker | Yahoo dropped or renamed it; the data card lists tickers with no data |

## 14. Where to read more

- [`todo.md`](../todo.md): status of every milestone, decisions taken on your behalf, what needs you.
- [`docs/memory.md`](memory.md): working notes, including the measured limitations of each statistical test.
- [`docs/adr/`](adr): nine decision records.
- [`docs/03-methodology.md`](03-methodology.md): why the rules are what they are.
