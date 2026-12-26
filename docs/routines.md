# Research routines: asking the same questions every day

A routine is a set of standing questions that quantlab answers on a schedule. Each run refreshes the data, makes a live forecast for each question, writes a report folder, and can send the answers to Telegram. The forecasts build a track record that scores them once their outcomes are known.

A routine has a name, such as `daily`, `equities` or `eth`. Everything it uses or writes is named after it:

| What | Where |
|---|---|
| Its questions | `$QUANTLAB_HOME/desk/questions.txt` for `daily`, `$QUANTLAB_HOME/desk/questions-NAME.txt` for any other |
| Its shadow forecasts (optional) | `$QUANTLAB_HOME/desk/shadow.txt` for `daily`, `$QUANTLAB_HOME/desk/shadow-NAME.txt` for any other |
| Its live signals (optional) | `$QUANTLAB_HOME/desk/signals.txt` for `daily`, `$QUANTLAB_HOME/desk/signals-NAME.txt` for any other |
| Its Telegram settings (optional) | `$QUANTLAB_HOME/desk/notify-NAME.conf`, or the shared `$QUANTLAB_HOME/desk/notify.conf` |
| Its log | `$QUANTLAB_HOME/logs/desk-NAME-YYYYMMDD.log` |
| Its once-a-day marker | `$QUANTLAB_HOME/logs/desk-NAME-YYYYMMDD.done` |
| Its schedule | `~/Library/LaunchAgents/com.quantlab.desk-NAME.plist`, written by `scripts/routine.sh` |
| Its answers | one folder per answer under `$QUANTLAB_HOME/desk/`, shared by all routines |

`$QUANTLAB_HOME` is `.quantlab` in the repository unless you set it. It is your research record and is not committed.

## Setting up a new research routine

### 1. Ask each question by hand, once

```
uv run quantlab ask "How volatile will SPY be over the next 30 days?"
```

Read the proposal: the test, how much it could detect, and the trial it spends. Then answer `y`.

- **This is the only step that needs your yes.** It registers the hypothesis and tests it on past data.
- **The routine never registers anything.** A question that has not been asked by hand is skipped and logged.
- **Free variations:** asking the same question with a different price level reuses the same test.
- **Variations that cost a trial:** a different horizon or kind of question registers a new test and spends one trial.

### 2. Write the questions file

`$QUANTLAB_HOME/desk/questions-equities.txt` holds one question per line, exactly as you asked them. Lines starting with `#` are comments.

```
# Equities, every trading morning
How volatile will SPY be over the next 30 days?
where QQQ will be in a week
```

**Optional: shadow forecasts.** The desk answers with the model the evidence supports: the candidate only after a *promising* or *supported* verdict, otherwise the simple benchmark, and a holdout verdict replaces the exploration one. To keep a forward record for a model the desk no longer answers with (for example one whose holdout was *inconclusive* only for lack of power), list its hypothesis in `shadow.txt`, one ID per line:

```
# HAR, 30-day BTC volatility: holdout inconclusive (2026-12-12)
H-2026-0007
```

After the questions, each listed hypothesis gets a live forecast from its candidate model (`quantlab hypothesis forecast H-...`). It is recorded for `hypothesis track-record`, never sent, and spends no trial. The track record then scores the candidate and the benchmark on outcomes that did not exist when either was frozen. Lines that are not hypothesis IDs are skipped and logged.

**Optional: live signals.** To keep a forward record of a trading rule, list its evaluated strategy hypothesis in `signals.txt` (`signals-NAME.txt` for a routine NAME), one ID per line:

```
# 200-day exit on the Nasdaq Composite (inconclusive, 2026-12-14)
H-2026-0027
```

After the shadow forecasts, each gets a live signal (`quantlab hypothesis signal H-...`): the position its frozen rule takes after the last observation. It is recorded, never sent, spends no trial and is never an order. Refresh the data the rule reads first: for a dataset built by `quantlab data excess`, add its source and then the dataset to the refresh list, for example `QUANTLAB_DESK_REFRESH="fdata:binance_spot_1d fdata:yahoo_index_daily excess:nasdaq_excess_daily"`.

### 3. Optional: send the answers to Telegram

- **One chat for every routine:** fill in `$QUANTLAB_HOME/desk/notify.conf`.
- **A routine with its own chat:** create `notify-NAME.conf`. It uses the same format and overrides the shared file for that routine.
- **The format** is at the top of `scripts/desk_daily.sh`:
  ```
  TELEGRAM_BOT_TOKEN=123456789:AA...
  TELEGRAM_CHAT_ID=123456789
  TELEGRAM_SEND_FAILURES=yes
  ```
- **Getting the values:**
  1. In Telegram, send `/newbot` to @BotFather to get a token.
  2. Send your bot any message.
  3. Read the chat id from `https://api.telegram.org/bot<TOKEN>/getUpdates`.
- **Keep the file private:** `chmod 600`.
- **What gets sent:** by default, **one message per run**: an executive summary of all the answers, with `[NAME]` in front for routines other than `daily`, plus a short notice when a run had problems. `TELEGRAM_FORMAT=each` sends every answer on its own instead.
- **A local model can write the summary:**
  ```
  DIGEST_MODEL=qwen4:35b-a3b-q4_K_M
  DIGEST_URL=http://127.0.0.1:11434/v1
  ```
  Ollama's OpenAI-compatible endpoint on the same machine is used; only loopback addresses are accepted, so nothing goes to a hosted model.
- **The summary is checked:** its text is used only if every figure in it appears in that day's answers and no verdict or forecasting wording is wrong. Otherwise, or if the model is unreachable, code writes the summary from each answer's headline lines. The log says which (`digest: model ... (figures checked)` or `digest: code (...)`).
- **Formatting:** the message is written in Markdown and sent with Telegram's HTML formatting (bold labels, bullets). If Telegram refuses the formatting, the same text is sent plain.
- **Optional: Claude when the local model is down.** The answers then go to Anthropic, so it's off by default:
  ```
  CLAUDE_FALLBACK=yes
  CLAUDE_MODEL=claude-opus-5-5        # the default; claude-haiku-5-5 is cheaper
  ```
  - **The API key** goes in `$QUANTLAB_HOME/desk/anthropic.key`, on one line, readable only by you (`chmod 600`; the routine refuses the file otherwise). To copy it from your laptop's shell without it appearing on screen:
    ```
    zsh -ic 'printf "%s\n" "$ANTHROPIC_API_KEY"' | ssh SERVER 'umask 077; cat > ~/Zettabyte/quantlab/.quantlab/desk/anthropic.key'
    ```
  - **When Claude is used:** only when the local model can't be reached. A local summary that fails the figure check goes to code, not to Claude. Claude's summary gets the same check.
- **How past forecasts did:** after the summary, one line per question compares the newest forecast whose outcome is known with what happened: last day, last week, last month, by the question's horizon.
  - Range questions show the 80% range, the close, whether it was inside, and how many ranges held so far. Only forecasts whose outcomes do not overlap are counted, and about 80% should hold. With fewer than 30 of them the count says little about calibration.
  - Volatility questions show the forecast and the realised volatility.
  - Until a first outcome is known, the line says when it is due. Code writes these lines; no model sees them. `TELEGRAM_FORMAT=each` leaves them out.
- **The trust details** (verdicts, intervals, data caveats) are in the report folders, which the message names.
- **Nothing is sent without the file.**

### Where the reports are stored

The report folders stay in `$QUANTLAB_HOME/desk/`. When `FD_DATA_ROOT` is set (`.env`), each run is also copied to quantlab's own space in the FinancialData warehouse, where every project can read it:

```
$FD_DATA_ROOT/spaces/quantlab/desk/NAME/2026-12-27T070130Z/
    message.md      the message sent, with how past forecasts did
    answers/...     each answer's report folder
```

Each run gets a new folder, never changed. This works without Telegram too (then there is no `message.md`). If storing fails, the message is still sent and the problem is reported.

### 4. Try it by hand

```
QUANTLAB_DESK_ROUTINE=equities QUANTLAB_DESK_REFRESH=fdata:fd_yahoo_1d scripts/desk_daily.sh; echo "exit $?"
less .quantlab/logs/desk-equities-$(date -u +%Y%m%d).log
```

- **Exit 0** means every step worked.
- **The data to refresh** is a space-separated list of `source:dataset` entries, each run as `quantlab data SOURCE --dataset-id DATASET`: `fdata:binance_spot_1d` (the default) refreshes a dataset from FinancialData, `excess:nasdaq_excess_daily` rebuilds a derived one. Refresh FinancialData itself first (its own sync); quantlab never downloads market data. The routine (and the MCP service, `scripts/mcp_service.sh`) runs in the repository folder, so the repository's `.env` (models, `FD_DATA_ROOT`) applies; units written before 2026-12-24 lack this, so reinstall them.
- **Runs that do nothing:** the routine works once per UTC day, so a second run that day does nothing. Set `QUANTLAB_DESK_FORCE=1` to force it. A forced run makes another live forecast from the same data, and the track record counts it once.

### 5. Schedule it

```
scripts/routine.sh install equities --at 06:30 --refresh "fdata:fd_yahoo_1d"
```

The routine now starts daily at 06:30 local time, at login and every hour. It does the work once per UTC day:
- **Mac off at the scheduled time:** the run happens after your next login.
- **Refresh fails:** nothing is asked, so there are no forecasts from stale data. The day stays open, and the next hourly start tries again. You get at most one problem notice a day.
- **Changing the schedule:** install again with new options; that replaces it.

**Managing routines:**

| Command | What it does |
|---|---|
| `scripts/routine.sh list` | Installed routines, their times, and whether launchd has them loaded |
| `scripts/routine.sh status NAME` | launchd's state and last exit code, and the end of the latest log |
| `scripts/routine.sh run NAME` | Starts it now (still once per day) |
| `scripts/routine.sh remove NAME` | Unschedules it; questions, logs and answers are kept |

**Choosing a time:**
- **Binance's daily bar** closes at 00:00 UTC, so any time after about 01:00 UTC sees yesterday's bar.
- **Yahoo's US bar** is final after about 21:00 UTC, so a morning run in Europe sees the previous session.

**What launchd can't do:**
- **It can't read protected folders.** If the repository is in `~/Documents`, `~/Desktop` or `~/Downloads`, macOS blocks background jobs from reading it. The routine then fails with exit code 126, and `launchd-desk-NAME.err` in the logs says "Operation not permitted"; `scripts/routine.sh status NAME` shows the exit code. There are two fixes:
  - **Move the repository** to a folder that isn't protected, such as `~/Developer/quantlab`. Run `make setup` there to rebuild the Python environment, then install the routine again. The research record moves with the repository.
  - **Give `/bin/bash` Full Disk Access** in System Settings → Privacy & Security → Full Disk Access. This is quicker, but broader: every bash script started in the background could then read all your files.
- **It needs you logged in.** A routine runs only while you're logged in to the Mac.
- **Waking the Mac:** to have the Mac wake itself, or start up if it's shut down, before a morning run, run once (it needs your password): `sudo pmset repeat wakeorpoweron MTWRFSU 06:55:00`. Starting up from fully off may not work on every Mac (laptops may need to be plugged in); waking from sleep is the reliable part.

### 6. Read the results

```
uv run quantlab hypothesis track-record H-...   # scored forecasts, once their outcomes are known
ls .quantlab/desk/                              # one folder per answer: answer.md, report.md, answer.json
```

**How much evidence to expect:**
- **Overlapping outcomes count once.** A forecast every day for 30 days ahead gives one independent outcome every 30 days. The track record judges on those.
- **The pace by horizon:** a 1-day question gives about 30 independent outcomes a month; a 30-day question gives about 12 a year.
- **What a short record can catch:** below 30 independent outcomes, only forecasts that are badly wrong.
- **No catch-up:** a missed day is not filled in afterwards. A forecast made once the outcome is known would not be a live forecast.

## Running on a server

An always-on Linux machine is a better home for routines than a laptop:
- **No missed days.**
- **No permission prompts for background jobs.**
- **Local models nearby.** A local language model can run on the same machine.

The research record then lives on the server, and your laptop works on it remotely.

**1. Install quantlab on the server:**

```
git clone https://github.com/alessioricco/quantlab.git ~/Zettabyte/quantlab
cd ~/Zettabyte/quantlab
uv python install 3.13
make setup
make check
```

**2. Move the research record there.** It must live in exactly one place.

On the laptop, make a verified backup:
```
uv run quantlab backup /tmp/quantlab-backup
```

Copy it across, then on the server:
```
uv run quantlab restore /tmp/quantlab-backup
```

- **The desk folder:** `$QUANTLAB_HOME/desk/` holds the answers, questions and `notify.conf`. Copy it separately, because the backup does not include it.
- **The old copy:** rename the laptop's `.quantlab` afterwards, so it can't be used by mistake.

**3. Schedule routines on the server** with `scripts/routine.sh`, which uses systemd user timers on Linux. The commands are the same as on a Mac:
- **Timing:** the timer starts the routine every hour at the minute of `--at`.
- **Missed starts:** `Persistent=true` runs a start that was missed while the machine was off.
- **No login needed:** routines keep running with nobody logged in if lingering is on. Check with `loginctl show-user $USER -p Linger`, and turn it on with `sudo loginctl enable-linger $USER`.

**4. Run commands from the laptop** with `scripts/ql`, which runs quantlab on the server over SSH:

```
export QUANTLAB_REMOTE="dgx:~/Zettabyte/quantlab"   # ssh host:checkout, e.g. in ~/.zshrc
scripts/ql hypothesis track-record H-2026-0008
scripts/ql ask "where will BTC be in a week"          # the yes/no prompt works in a terminal
```

**5. Optional: MCP for agents.**
- **On the server:** `scripts/mcp_service.sh install` runs `quantlab mcp --http` as a user service. It listens on 127.0.0.1 only, with a bearer token kept in `$QUANTLAB_HOME/mcp.env`, readable only by you.
  - **If the port is taken:** the default port is 8765. If another program already uses it, the installer refuses and asks for another, for example `--port 8766`.
  - **The installer checks:** it waits until the server is actually listening.
- **From the laptop**, open a tunnel and point the client at it:
  ```
  ssh -N -L 8765:127.0.0.1:8765 dgx      # keep it open; use your port if you chose another
  # MCP endpoint: http://127.0.0.1:8765/mcp
  # header: Authorization: Bearer <token>
  ```
  `ssh dgx '~/Zettabyte/quantlab/scripts/mcp_service.sh token'` prints the token.
- **Holdout approvals stay command-line only, by design:** use `scripts/ql holdout pending` and `scripts/ql holdout approve`.

**Market data from FinancialData on the server.** FinancialData runs on the server too, with its warehouse beside the projects (`~/Zettabyte/FinanceWarehouse` on turing) and its own scheduled sync; quantlab's `.env` there sets `FD_DATA_ROOT` to it, and the FinancialData checkout sits beside quantlab's (`../FinancialData`) for the `fdata` extra. quantlab only reads it.

**6. Updating the server.** Never commit on the server. It only pulls what you pushed from your development machine:
```
cd ~/Zettabyte/quantlab && git pull --ff-only && make setup
```
A local `pre-commit` hook (`.git/hooks/`, not part of the repository) can enforce this by refusing commits.
Routines pick up the new code at their next start. Restart the MCP service with `systemctl --user restart quantlab-mcp`.

## Rules that keep the record honest

- **Each test is registered once, by you.** The routine only makes forecasts from hypotheses that are already evaluated. It never answers a prompt, never registers, and never calls a language model (`--no-model`).
- **One record.** Run every routine against the same `$QUANTLAB_HOME`. Two machines writing two copies of the record would split the trial count that the statistics depend on. To move the record, use `quantlab backup` and `quantlab restore`.
- **What leaves the machine:** market-data downloads, and the answers you send to Telegram.
