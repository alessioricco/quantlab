#!/bin/bash
# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
# A research routine: refresh market data, then ask a routine's standing questions.
#
#   scripts/desk_daily.sh                              # the routine "daily"
#   QUANTLAB_DESK_ROUTINE=equities scripts/desk_daily.sh
#
# Install one on a schedule with scripts/routine.sh; the process is in docs/routines.md.
#
# Questions come from $QUANTLAB_HOME/desk/questions.txt for the routine "daily" and from
# $QUANTLAB_HOME/desk/questions-NAME.txt for a routine NAME, one per line ('#' starts a
# comment), for example:
#   How likely is BTC to be above 100k in 30 days?
#
# Each question is asked with --no-model (nothing leaves the machine but the market-data
# download) and with no input: a question whose hypothesis is already registered and
# evaluated gets a fresh live forecast; one that would need a new hypothesis stops at the
# registration prompt and registers nothing. Ask it once by hand first.
#
# Shadow forecasts: $QUANTLAB_HOME/desk/shadow.txt (shadow-NAME.txt for a routine NAME)
# lists hypothesis IDs, one per line. After the questions, each gets a live forecast
# from its candidate model (`quantlab hypothesis forecast ID`), recorded for its track
# record and never sent. Use it for a model the desk does not answer with, such as one
# whose holdout was inconclusive, so its forward record keeps growing.
#
# Live signals: $QUANTLAB_HOME/desk/signals.txt (signals-NAME.txt for a routine NAME)
# lists strategy hypothesis IDs. After the shadow forecasts, each gets a live signal
# (`quantlab hypothesis signal ID`): the position its frozen rule takes after the last
# observation, recorded as a forward record and never sent (never an order).
#
# Environment (all optional):
#   QUANTLAB_HOME          the research record (default: <repo>/.quantlab)
#   QUANTLAB_BIN           the quantlab command (default: <repo>/.venv/bin/quantlab)
#   QUANTLAB_DESK_ROUTINE  the routine's name: lower-case letters, digits, '-'
#                          (default: daily)
#   QUANTLAB_DESK_NOT_BEFORE  HH:MM local time; a start before it does nothing (the
#                          installer sets it to the routine's time, so hourly retries
#                          never do the day's work early)
#   QUANTLAB_DESK_FORCE    1 to run even if today (UTC) is already done
#   QUANTLAB_DESK_NOTIFY   the notification settings (default:
#                          $QUANTLAB_HOME/desk/notify-NAME.conf if it exists, else
#                          $QUANTLAB_HOME/desk/notify.conf)
#   QUANTLAB_DESK_REFRESH  data to refresh, space-separated; each entry is source:dataset
#                          (quantlab data SOURCE --dataset-id DATASET), e.g.
#                          "fdata:binance_spot_1d fdata:yahoo_index_daily
#                          excess:nasdaq_excess_daily" (default: fdata:binance_spot_1d)
# Output is appended to $QUANTLAB_HOME/logs/desk-NAME-YYYYMMDD.log. Exit status: 0 when
# every step succeeded, 1 otherwise (the log says which), 2 for a bad routine name.
#
# Once a day: when every refresh succeeded and the questions were asked, the UTC day is
# marked done for the routine (desk-NAME-YYYYMMDD.done) and later starts that day exit at once. So it can
# be started often (at 07:00, at login after a shutdown, hourly) and runs once. A failed
# refresh asks nothing and leaves the day open for the next start; a question that needs
# your yes does not (retrying cannot answer it). Problems are notified at most once a day.
#
# Telegram (optional, a function of this script, not of quantlab): if the notify file
# exists, the run's answers are also sent, as plain text, to a Telegram chat (prefixed
# [NAME] for routines other than daily), and a short notice when the run had problems.
# The report folders are written as before. By default one message, an executive
# summary of all answers, is sent at the end (scripts/desk_digest.py): a local model
# words it if its figures pass quantlab's grounding check, otherwise code does. The
# file holds KEY=VALUE lines ('#' comments); it is read, never executed:
#   TELEGRAM_BOT_TOKEN=123456:ABC...   from @BotFather
#   TELEGRAM_CHAT_ID=123456789         your chat with the bot (see getUpdates)
#   TELEGRAM_SEND_FAILURES=yes         yes (default) or no
#   TELEGRAM_FORMAT=digest             digest (default: one summary) or each (one per answer)
#   DIGEST_MODEL=qwen4:35b-a3b-q4_K_M  a local model for the summary (empty: code writes it)
#   DIGEST_URL=http://127.0.0.1:11434/v1   its OpenAI-compatible URL; loopback only
#   CLAUDE_FALLBACK=no                 yes: Claude writes the summary when the local model
#                                      is unreachable (the answers then go to Anthropic)
#   CLAUDE_MODEL=claude-opus-5-5       the Claude model for that fallback
#   CLAUDE_KEY_FILE=...                default $QUANTLAB_HOME/desk/anthropic.key: one line,
#                                      the API key; must be readable only by you
# The digest is sent formatted (Telegram HTML, from the summary's Markdown); if Telegram
# refuses the formatting, the same text goes out as plain text.
# After the summary, code adds how past forecasts did: per question, the newest forecast
# whose outcome is known beside what happened (digest format only).
# Keep it private (chmod 600). The token is passed to curl on stdin, never on its
# command line, and never written to the log.
#
# Storage: when FD_DATA_ROOT is set (.env), each run's report folders and message are also
# copied to $FD_DATA_ROOT/spaces/quantlab/desk/NAME/ (scripts/desk_archive.py), the one
# place in the FinancialData warehouse quantlab may write.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export QUANTLAB_HOME="${QUANTLAB_HOME:-$REPO/.quantlab}"
QL="${QUANTLAB_BIN:-$REPO/.venv/bin/quantlab}"
PY="${QUANTLAB_PYTHON:-$REPO/.venv/bin/python}"
ROUTINE="${QUANTLAB_DESK_ROUTINE:-daily}"
if ! printf '%s' "$ROUTINE" | grep -Eq '^[a-z0-9][a-z0-9-]{0,39}$'; then
  echo "desk_daily.sh: bad routine name '$ROUTINE' (lower-case letters, digits, '-')" >&2
  exit 2
fi
DESK="$QUANTLAB_HOME/desk"
if [ "$ROUTINE" = daily ]; then
  QUESTIONS="$DESK/questions.txt"
  SHADOW="$DESK/shadow.txt"
  SIGNALS="$DESK/signals.txt"
  TAG=""
else
  QUESTIONS="$DESK/questions-$ROUTINE.txt"
  SHADOW="$DESK/shadow-$ROUTINE.txt"
  SIGNALS="$DESK/signals-$ROUTINE.txt"
  TAG="[$ROUTINE] "
fi
minutes() { echo $((10#${1%%:*} * 60 + 10#${1##*:})); }
NOT_BEFORE="${QUANTLAB_DESK_NOT_BEFORE:-}"
if [ -n "$NOT_BEFORE" ] && ! printf '%s' "$NOT_BEFORE" | grep -Eq '^([01][0-9]|2[0-3]):[0-5][0-9]$'; then
  echo "desk_daily.sh: QUANTLAB_DESK_NOT_BEFORE needs HH:MM, not '$NOT_BEFORE'" >&2
  exit 2
fi
mkdir -p "$QUANTLAB_HOME/logs"
DAY="$(date -u +%Y%m%d)"
LOG="$QUANTLAB_HOME/logs/desk-$ROUTINE-$DAY.log"
DONE="$QUANTLAB_HOME/logs/desk-$ROUTINE-$DAY.done"
if [ -n "${QUANTLAB_DESK_NOTIFY:-}" ]; then
  NOTIFY="$QUANTLAB_DESK_NOTIFY"
elif [ -f "$DESK/notify-$ROUTINE.conf" ]; then
  NOTIFY="$DESK/notify-$ROUTINE.conf"
else
  NOTIFY="$DESK/notify.conf"
fi
TG_LIMIT=4000  # Telegram allows 4096 characters; leave room for the cut notice
status=0
if [ -f "$DONE" ] && [ "${QUANTLAB_DESK_FORCE:-0}" != "1" ]; then
  echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) already done today ($DONE); nothing to do" >> "$LOG"
  exit 0
fi
if [ -n "$NOT_BEFORE" ] && [ "${QUANTLAB_DESK_FORCE:-0}" != "1" ]; then
  now="${QUANTLAB_DESK_CLOCK:-$(date +%H:%M)}"  # QUANTLAB_DESK_CLOCK: tests only
  if [ "$(minutes "$now")" -lt "$(minutes "$NOT_BEFORE")" ]; then
    echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $now is before $NOT_BEFORE; nothing to do yet" >> "$LOG"
    exit 0
  fi
fi
refreshed=1
PROBLEMS="$(mktemp "${TMPDIR:-/tmp}/desk-problems.XXXXXX")"

problem() {  # log a problem and remember it for the failure notice
  echo "!! $*"
  echo "- $*" >> "$PROBLEMS"
  status=1
}

TG_TOKEN=""
TG_CHAT=""
TG_FAILURES=yes
TG_FORMAT=digest
DIGEST_MODEL=""
DIGEST_URL="http://127.0.0.1:11434/v1"
CLAUDE_FALLBACK=no
CLAUDE_MODEL="claude-opus-5-5"
CLAUDE_KEY_FILE="$DESK/anthropic.key"
read_notify() {  # parse the notify file without executing it
  [ -f "$NOTIFY" ] || return 0
  case "$(ls -l "$NOTIFY" | cut -c5-10)" in
    ------) ;;
    *) echo "!! $(basename "$NOTIFY") is readable by other users; run: chmod 600 $NOTIFY" ;;
  esac
  local key value
  while IFS='=' read -r key value || [ -n "$key" ]; do
    key="$(printf '%s' "$key" | tr -d '[:space:]')"
    value="$(printf '%s' "$value" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
    case "$key" in
      ''|'#'*) ;;
      TELEGRAM_BOT_TOKEN) TG_TOKEN="$value" ;;
      TELEGRAM_CHAT_ID) TG_CHAT="$value" ;;
      TELEGRAM_SEND_FAILURES) TG_FAILURES="$value" ;;
      TELEGRAM_FORMAT) TG_FORMAT="$value" ;;
      DIGEST_MODEL) DIGEST_MODEL="$value" ;;
      DIGEST_URL) DIGEST_URL="$value" ;;
      CLAUDE_FALLBACK) CLAUDE_FALLBACK="$value" ;;
      CLAUDE_MODEL) CLAUDE_MODEL="$value" ;;
      CLAUDE_KEY_FILE) CLAUDE_KEY_FILE="$value" ;;
      *) echo "!! notify.conf: unknown setting $key (ignored)" ;;
    esac
  done < "$NOTIFY"
  # Strict formats: nothing in them can reach curl's config as anything but a value.
  if [ -n "$TG_TOKEN" ] && ! printf '%s' "$TG_TOKEN" | grep -Eq '^[0-9]+:[A-Za-z0-9_-]+$'; then
    problem "notify.conf: TELEGRAM_BOT_TOKEN does not look like a bot token; nothing will be sent"
    TG_TOKEN=""
  fi
  if [ -n "$TG_CHAT" ] && ! printf '%s' "$TG_CHAT" | grep -Eq '^(-?[0-9]+|@[A-Za-z0-9_]+)$'; then
    problem "notify.conf: TELEGRAM_CHAT_ID is not a chat id; nothing will be sent"
    TG_CHAT=""
  fi
  if [ -n "$TG_TOKEN" ] && [ -z "$TG_CHAT" ]; then
    problem "notify.conf: TELEGRAM_CHAT_ID is missing; nothing will be sent"
  fi
  case "$TG_FORMAT" in
    digest|each) ;;
    *) problem "notify.conf: TELEGRAM_FORMAT must be digest or each; using digest"; TG_FORMAT=digest ;;
  esac
  if [ -n "$DIGEST_MODEL" ] && ! printf '%s' "$DIGEST_MODEL" | grep -Eq '^[A-Za-z0-9._:/-]{1,100}$'; then
    problem "notify.conf: DIGEST_MODEL is not a model name; code will write the summary"
    DIGEST_MODEL=""
  fi
  case "$CLAUDE_FALLBACK" in
    yes|no) ;;
    *) problem "notify.conf: CLAUDE_FALLBACK must be yes or no; using no"; CLAUDE_FALLBACK=no ;;
  esac
  if ! printf '%s' "$CLAUDE_MODEL" | grep -Eq '^claude-[a-z0-9.-]{1,60}$'; then
    problem "notify.conf: CLAUDE_MODEL is not a Claude model name; Claude fallback off"
    CLAUDE_FALLBACK=no
  fi
}

CLAUDE_KEY=""
claude_key() {  # set CLAUDE_KEY if the fallback is on and the key file is private
  CLAUDE_KEY=""
  [ "$CLAUDE_FALLBACK" = yes ] || return 1
  if [ ! -f "$CLAUDE_KEY_FILE" ]; then
    problem "no Claude key at $CLAUDE_KEY_FILE; Claude fallback off"
    return 1
  fi
  case "$(ls -l "$CLAUDE_KEY_FILE" | cut -c5-10)" in
    ------) ;;
    *) problem "$(basename "$CLAUDE_KEY_FILE") is readable by other users; Claude fallback off (chmod 600 $CLAUDE_KEY_FILE)"
       return 1 ;;
  esac
  local key
  key="$(head -1 "$CLAUDE_KEY_FILE" | tr -d '[:space:]')"
  if ! printf '%s' "$key" | grep -Eq '^sk-ant-[A-Za-z0-9_-]{10,}$'; then
    problem "$(basename "$CLAUDE_KEY_FILE") does not hold an Anthropic API key; Claude fallback off"
    return 1
  fi
  CLAUDE_KEY="$key"
}

tg_post() {  # $1: message file, $2: parse mode or empty; sets TG_WHY; 0 when sent
  local msg resp code mode=()
  [ -n "${2:-}" ] && mode=(--data-urlencode "parse_mode=$2")
  msg="$(mktemp "${TMPDIR:-/tmp}/desk-msg.XXXXXX")"
  resp="$(mktemp "${TMPDIR:-/tmp}/desk-resp.XXXXXX")"
  if [ "$(wc -c < "$1")" -gt "$TG_LIMIT" ]; then
    # Cut on bytes, then drop a character split in two, so the text stays valid UTF-8.
    { head -c "$TG_LIMIT" "$1" | iconv -c -f UTF-8 -t UTF-8
      printf '\n\n(cut; the full answer is in its report folder)\n'; } > "$msg"
  else
    cat "$1" > "$msg"
  fi
  code="$(printf 'url = "https://api.telegram.org/bot%s/sendMessage"\n' "$TG_TOKEN" |
    curl -sS --max-time 30 -o "$resp" -w '%{http_code}' -K - \
      --data-urlencode "chat_id=$TG_CHAT" \
      --data-urlencode "text@$msg" \
      ${mode[@]+"${mode[@]}"} \
      --data-urlencode 'link_preview_options={"is_disabled":true}' 2>&1)"
  local ok=1 why
  if grep -q '"ok":true' "$resp" 2>/dev/null; then
    ok=0
  else
    why="$(grep -o '"description":"[^"]*"' "$resp" 2>/dev/null | cut -d'"' -f4)"
    TG_WHY="HTTP $code${why:+: $why}"
  fi
  rm -f "$msg" "$resp"
  return $ok
}

tg_send() {  # $1: a file holding the message (plain text)
  [ -n "$TG_TOKEN" ] && [ -n "$TG_CHAT" ] || return 0
  if tg_post "$1" ""; then
    echo "-- telegram: sent"
  else
    problem "telegram: not sent ($TG_WHY)"
  fi
}

answer_folders() { ls -1 "$DESK" 2>/dev/null; }
ANSWERS="$(mktemp "${TMPDIR:-/tmp}/desk-answers.XXXXXX")"
MESSAGE="$(mktemp "${TMPDIR:-/tmp}/desk-message.XXXXXX")"  # the digest, to be stored
trap 'rm -f "$PROBLEMS" "$ANSWERS" "$MESSAGE"' EXIT

send_answer() {  # $1: a report folder; one message with that answer
  local text
  text="$(mktemp "${TMPDIR:-/tmp}/desk-text.XXXXXX")"
  { printf '%squantlab: %s\n\n' "$TAG" "$2"; sed 's/\*\*//g' "$1/answer.md"; } > "$text"
  tg_send "$text" < /dev/null
  rm -f "$text"
}

send_digest() {  # one message summarising every answer of this run
  local out err html folders=() claude=()
  while IFS= read -r line; do folders+=("${line%%$'\t'*}"); done < "$ANSWERS"
  claude_key && claude=(--claude-model "$CLAUDE_MODEL")
  out="$(mktemp "${TMPDIR:-/tmp}/desk-digest.XXXXXX")"
  err="$(mktemp "${TMPDIR:-/tmp}/desk-digest-err.XXXXXX")"
  html="$(mktemp "${TMPDIR:-/tmp}/desk-digest-html.XXXXXX")"
  # The key reaches the helper in its environment only: not argv, not the log.
  if (cd "$REPO" && ANTHROPIC_API_KEY="$CLAUDE_KEY" exec "$PY" scripts/desk_digest.py --look-back \
    --model "$DIGEST_MODEL" --url "$DIGEST_URL" ${claude[@]+"${claude[@]}"} --html-out "$html" \
    "${folders[@]}") > "$out" 2> "$err" < /dev/null; then
    cat "$err"
    cat "$out" > "$MESSAGE"
    { printf '%s' "$TAG"; cat "$html"; } > "$html.tagged"
    if tg_post "$html.tagged" HTML; then
      echo "-- telegram: sent"
    else
      echo "-- telegram: formatting refused ($TG_WHY); sent as plain text"
      { printf '%s' "$TAG"; sed 's/\*\*//g' "$out"; } > "$out.tagged"
      tg_send "$out.tagged"
    fi
  else
    problem "digest failed ($(tail -1 "$err")); sending each answer instead"
    while IFS=$'\t' read -r folder question; do send_answer "$folder" "$question"; done < "$ANSWERS"
  fi
  rm -f "$out" "$out.tagged" "$err" "$html" "$html.tagged"
  CLAUDE_KEY=""
}

store_run() {  # copy this run's reports and message to quantlab's space in the warehouse
  local out folders=() message=()
  while IFS= read -r line; do folders+=("${line%%$'\t'*}"); done < "$ANSWERS"
  [ -s "$MESSAGE" ] && message=(--message "$MESSAGE")
  # In the repository, so FD_DATA_ROOT is read from .env.
  if out="$(cd "$REPO" && "$PY" scripts/desk_archive.py --routine "$ROUTINE" \
    ${message[@]+"${message[@]}"} "${folders[@]}" 2>&1 < /dev/null)"; then
    echo "-- $out"
  else
    problem "reports not stored: $(printf '%s' "$out" | tail -1)"
  fi
}

{
  echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) desk routine $ROUTINE (home $QUANTLAB_HOME)"
  read_notify
  for entry in ${QUANTLAB_DESK_REFRESH:-fdata:binance_spot_1d}; do
    source="${entry%%:*}"
    echo "-- refresh: $entry"
    if [ "$source" != "$entry" ]; then
      set -- --dataset-id "${entry#*:}"
    else
      set --
    fi
    # In the repository: the CLI reads .env (the warehouse path, FD_DATA_ROOT) from the
    # working directory, and systemd and launchd start this script in the home folder.
    if ! (cd "$REPO" && "$QL" data "$source" "$@" < /dev/null); then
      problem "refresh of $entry failed"
      refreshed=0
    fi
  done
  if [ "$refreshed" = 0 ]; then
    # Asking now would forecast from stale data and, with the hourly retries, resend
    # the answers every hour. Leave the day open; the next start tries again.
    problem "questions not asked: the data could not be refreshed; the next start will try again"
  elif [ ! -f "$QUESTIONS" ]; then
    problem "no questions file at $QUESTIONS; nothing asked"
  else
    while IFS= read -r question || [ -n "$question" ]; do
      case "$question" in ''|'#'*) continue ;; esac
      echo "-- ask: $question"
      before="$(answer_folders)"
      if ! "$QL" ask "$question" --no-model < /dev/null; then
        problem "not answered: '$question' (a new hypothesis needs your yes: ask it by hand)"
        continue
      fi
      # The answer is in the report folder this ask created.
      for folder in $(answer_folders); do
        if ! printf '%s\n' "$before" | grep -qxF "$folder" && [ -f "$DESK/$folder/answer.md" ]; then
          if [ "$TG_FORMAT" = each ]; then
            send_answer "$DESK/$folder" "$question"
          fi
          printf '%s\t%s\n' "$DESK/$folder" "$question" >> "$ANSWERS"
        fi
      done
    done < "$QUESTIONS"
    if [ -f "$SHADOW" ]; then
      while IFS= read -r hid || [ -n "$hid" ]; do
        case "$hid" in ''|'#'*) continue ;; esac
        if ! [[ "$hid" =~ ^H-[0-9]{4}-[0-9]{4}$ ]]; then
          problem "shadow line '$hid' is not a hypothesis ID (H-YYYY-NNNN); skipped"
          continue
        fi
        echo "-- shadow forecast: $hid"
        if ! "$QL" hypothesis forecast "$hid" < /dev/null; then
          problem "shadow forecast of $hid failed"
        fi
      done < "$SHADOW"
    fi
    if [ -f "$SIGNALS" ]; then
      while IFS= read -r hid || [ -n "$hid" ]; do
        case "$hid" in ''|'#'*) continue ;; esac
        if ! [[ "$hid" =~ ^H-[0-9]{4}-[0-9]{4}$ ]]; then
          problem "signal line '$hid' is not a hypothesis ID (H-YYYY-NNNN); skipped"
          continue
        fi
        echo "-- live signal: $hid"
        if ! "$QL" hypothesis signal "$hid" < /dev/null; then
          problem "live signal of $hid failed"
        fi
      done < "$SIGNALS"
    fi
  fi
  if [ -s "$ANSWERS" ]; then
    if [ "$TG_FORMAT" = digest ] && [ -n "$TG_TOKEN" ] && [ -n "$TG_CHAT" ]; then
      send_digest
    fi
    store_run
  fi
  if [ "$refreshed" = 1 ] && [ -f "$QUESTIONS" ]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$DONE"
    echo "== day $DAY marked done"
  else
    echo "== day $DAY left open: the next start will try again"
  fi
  # At most one problem notice a day, however many hourly retries fail.
  NOTIFIED="$QUANTLAB_HOME/logs/desk-$ROUTINE-$DAY.notified"
  if [ "$status" != 0 ] && [ -s "$PROBLEMS" ] && [ "$TG_FAILURES" != no ] && [ ! -f "$NOTIFIED" ] &&
    [ -n "$TG_TOKEN" ] && [ -n "$TG_CHAT" ]; then
    : > "$NOTIFIED"
    notice="$(mktemp "${TMPDIR:-/tmp}/desk-notice.XXXXXX")"
    { echo "${TAG}quantlab desk: the run of $DAY had problems"
      cat "$PROBLEMS"
      echo "Log: $LOG"; } > "$notice"
    tg_send "$notice" < /dev/null
    rm -f "$notice"
  fi
  echo "== done (status $status)"
} >> "$LOG" 2>&1
exit $status
