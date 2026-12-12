# Research routines: asking the same questions every day

A routine is a set of standing questions that quantlab answers on a schedule. Each run refreshes the data, makes a live forecast for each question, writes a report folder, and can send the answers to Telegram. The forecasts build a track record that scores them once their outcomes are known.

A routine has a name, such as `daily`, `equities` or `eth`. Everything it uses or writes is named after it:

| What | Where |
|---|---|
| Its questions | `$QUANTLAB_HOME/desk/questions.txt` for `daily`, `$QUANTLAB_HOME/desk/questions-NAME.txt` for any other |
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
- **What gets sent:** each answer as plain text, with `[NAME]` in front for routines other than `daily`, plus a short notice when a run had problems.
- **Nothing is sent without the file.**

### 4. Try it by hand

```
QUANTLAB_DESK_ROUTINE=equities QUANTLAB_DESK_REFRESH=yahoo scripts/desk_daily.sh; echo "exit $?"
less .quantlab/logs/desk-equities-$(date -u +%Y%m%d).log
```

- **Exit 0** means every step worked.
- **The data to refresh** is a space-separated list of sources: `binance`, `yahoo`, or `source:dataset` such as `yahoo:yahoo_crypto_daily`.
- **Runs that do nothing:** the routine works once per UTC day, so a second run that day does nothing. Set `QUANTLAB_DESK_FORCE=1` to force it. A forced run makes another live forecast from the same data, and the track record counts it once.

### 5. Schedule it

```
scripts/routine.sh install equities --at 06:30 --refresh "yahoo"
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

## Rules that keep the record honest

- **Each test is registered once, by you.** The routine only makes forecasts from hypotheses that are already evaluated. It never answers a prompt, never registers, and never calls a language model (`--no-model`).
- **One record.** Run every routine against the same `$QUANTLAB_HOME`. Two machines writing two copies of the record would split the trial count that the statistics depend on. To move the record, use `quantlab backup` and `quantlab restore`.
- **What leaves the machine:** market-data downloads, and the answers you send to Telegram.
