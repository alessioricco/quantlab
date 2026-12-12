#!/bin/bash
# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
# The research desk's daily routine: refresh market data, then ask the standing questions.
#
#   scripts/desk_daily.sh
#
# Questions come from $QUANTLAB_HOME/desk/questions.txt, one per line ('#' starts a
# comment), for example:
#   How likely is BTC to be above 100k in 30 days?
#
# Each question is asked with --no-model (nothing leaves the machine but the market-data
# download) and with no input: a question whose hypothesis is already registered and
# evaluated gets a fresh live forecast; one that would need a new hypothesis stops at the
# registration prompt and registers nothing. Ask it once by hand first.
#
# Environment (all optional):
#   QUANTLAB_HOME          the research record (default: <repo>/.quantlab)
#   QUANTLAB_BIN           the quantlab command (default: <repo>/.venv/bin/quantlab)
#   QUANTLAB_DESK_FORCE    1 to run even if today (UTC) is already done
#   QUANTLAB_DESK_REFRESH  data to refresh, space-separated; each entry is a source
#                          (binance, yahoo) or source:dataset, e.g.
#                          "binance yahoo yahoo:yahoo_crypto_daily" (default: binance)
# Output is appended to $QUANTLAB_HOME/logs/desk-daily-YYYYMMDD.log. Exit status: 0 when
# every step succeeded, 1 otherwise (the log says which).
#
# Once a day: when every refresh succeeded and the questions were asked, the UTC day is
# marked done (desk-daily-YYYYMMDD.done) and later starts that day exit at once. So it can
# be started often (at 07:00, at login after a shutdown, hourly) and runs once. A failed
# refresh leaves the day open for the next start; a question that needs your yes does not
# (retrying cannot answer it).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export QUANTLAB_HOME="${QUANTLAB_HOME:-$REPO/.quantlab}"
QL="${QUANTLAB_BIN:-$REPO/.venv/bin/quantlab}"
QUESTIONS="$QUANTLAB_HOME/desk/questions.txt"
mkdir -p "$QUANTLAB_HOME/logs"
DAY="$(date -u +%Y%m%d)"
LOG="$QUANTLAB_HOME/logs/desk-daily-$DAY.log"
DONE="$QUANTLAB_HOME/logs/desk-daily-$DAY.done"
status=0
if [ -f "$DONE" ] && [ "${QUANTLAB_DESK_FORCE:-0}" != "1" ]; then
  echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) already done today ($DONE); nothing to do" >> "$LOG"
  exit 0
fi
refreshed=1

{
  echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) desk daily routine (home $QUANTLAB_HOME)"
  for entry in ${QUANTLAB_DESK_REFRESH:-binance}; do
    source="${entry%%:*}"
    echo "-- refresh: $entry"
    if [ "$source" != "$entry" ]; then
      set -- --dataset-id "${entry#*:}"
    else
      set --
    fi
    if ! "$QL" data "$source" "$@" < /dev/null; then
      echo "!! refresh of $entry failed; questions use the data already there"
      status=1
      refreshed=0
    fi
  done
  if [ ! -f "$QUESTIONS" ]; then
    echo "!! no questions file at $QUESTIONS; nothing asked"
    status=1
  else
    while IFS= read -r question || [ -n "$question" ]; do
      case "$question" in ''|'#'*) continue ;; esac
      echo "-- ask: $question"
      if ! "$QL" ask "$question" --no-model < /dev/null; then
        echo "!! the question was not answered (a new hypothesis needs your yes: ask it by hand)"
        status=1
      fi
    done < "$QUESTIONS"
  fi
  if [ "$refreshed" = 1 ] && [ -f "$QUESTIONS" ]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$DONE"
    echo "== day $DAY marked done"
  else
    echo "== day $DAY left open: the next start will try again"
  fi
  echo "== done (status $status)"
} >> "$LOG" 2>&1
exit $status
