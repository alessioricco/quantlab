#!/bin/bash
# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
# Install, remove and inspect scheduled research routines on macOS (launchd). A routine
# runs scripts/desk_daily.sh with its own questions file; the whole process is in
# docs/routines.md.
#
#   scripts/routine.sh install NAME [--at HH:MM] [--refresh "binance yahoo"]
#   scripts/routine.sh remove NAME
#   scripts/routine.sh list
#   scripts/routine.sh status NAME
#   scripts/routine.sh run NAME          # start it now (it still runs once per day)
#
# install writes ~/Library/LaunchAgents/com.quantlab.desk-NAME.plist and loads it: the
# routine starts daily at --at (default 07:00 local time), at login and every hour, and
# desk_daily.sh does the work once per UTC day. Installing again replaces it.
#
# Environment (optional): QUANTLAB_HOME (default <repo>/.quantlab), and
# QUANTLAB_LAUNCH_AGENTS (default ~/Library/LaunchAgents; used by the tests).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
QHOME="${QUANTLAB_HOME:-$REPO/.quantlab}"
mkdir -p "$QHOME" 2>/dev/null
QHOME="$(cd "$QHOME" && pwd)"
AGENTS="${QUANTLAB_LAUNCH_AGENTS:-$HOME/Library/LaunchAgents}"
DOMAIN="gui/$(id -u)"

usage() {
  sed -n '8,12p' "$0" | sed 's/^# *//' >&2
  exit 2
}
die() {
  echo "routine.sh: $*" >&2
  exit 2
}
check_name() {
  printf '%s' "${1:-}" | grep -Eq '^[a-z0-9][a-z0-9-]{0,39}$' ||
    die "bad routine name '${1:-}' (lower-case letters, digits, '-')"
}
label() { echo "com.quantlab.desk-$1"; }
plist_of() { echo "$AGENTS/$(label "$1").plist"; }
xml() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }
questions_of() {
  if [ "$1" = daily ]; then echo "$QHOME/desk/questions.txt"; else echo "$QHOME/desk/questions-$1.txt"; fi
}

install() {
  local name="$1" at="07:00" refresh="binance"
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      --at) [ $# -ge 2 ] || usage; at="$2"; shift 2 ;;
      --refresh) [ $# -ge 2 ] || usage; refresh="$2"; shift 2 ;;
      *) die "unknown option '$1'" ;;
    esac
  done
  printf '%s' "$at" | grep -Eq '^([01][0-9]|2[0-3]):[0-5][0-9]$' || die "--at needs HH:MM, e.g. 07:00"
  printf '%s' "$refresh" | grep -Eq '^[a-z0-9_:-]+( [a-z0-9_:-]+)*$' ||
    die "--refresh takes sources such as 'binance yahoo yahoo:yahoo_crypto_daily'"
  local hour minute plist
  hour=$((10#${at%%:*}))
  minute=$((10#${at##*:}))
  plist="$(plist_of "$name")"
  mkdir -p "$AGENTS" "$QHOME/logs"
  cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<!-- Written by scripts/routine.sh (quantlab research routine '$name'); see docs/routines.md. -->
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$(label "$name")</string>
  <key>ProgramArguments</key>
  <array>
    <string>$(xml "$REPO/scripts/desk_daily.sh")</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>QUANTLAB_HOME</key>
    <string>$(xml "$QHOME")</string>
    <key>QUANTLAB_DESK_ROUTINE</key>
    <string>$name</string>
    <key>QUANTLAB_DESK_REFRESH</key>
    <string>$refresh</string>
  </dict>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>$hour</integer>
    <key>Minute</key>
    <integer>$minute</integer>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>StartInterval</key>
  <integer>3600</integer>
  <key>StandardOutPath</key>
  <string>$(xml "$QHOME/logs/launchd-desk-$name.out")</string>
  <key>StandardErrorPath</key>
  <string>$(xml "$QHOME/logs/launchd-desk-$name.err")</string>
</dict>
</plist>
EOF
  if command -v plutil > /dev/null && ! plutil -lint "$plist" > /dev/null; then
    rm -f "$plist"
    die "the generated launch agent did not validate; nothing was installed"
  fi
  launchctl bootout "$DOMAIN/$(label "$name")" 2> /dev/null # replace a loaded one
  if ! launchctl bootstrap "$DOMAIN" "$plist"; then
    echo "routine.sh: launchctl could not load $plist" >&2
    exit 1
  fi
  echo "installed routine '$name': daily at $at local time, at login and hourly until the day is done"
  echo "  refreshes: $refresh"
  echo "  questions: $(questions_of "$name")"
  [ -f "$(questions_of "$name")" ] ||
    echo "  warning: no questions file yet; create it (ask each question by hand once first)"
  echo "  logs:      $QHOME/logs/desk-$name-YYYYMMDD.log"
}

installed() { [ -f "$(plist_of "$1")" ] || { echo "routine '$1' is not installed"; exit 1; }; }

case "${1:-}" in
  install) [ $# -ge 2 ] || usage; check_name "$2"; install "${@:2}" ;;
  remove)
    [ $# -eq 2 ] || usage; check_name "$2"; installed "$2"
    launchctl bootout "$DOMAIN/$(label "$2")" 2> /dev/null
    rm -f "$(plist_of "$2")"
    echo "removed routine '$2' (its questions, logs and answers are kept)"
    ;;
  list)
    [ $# -eq 1 ] || usage
    found=0
    for f in "$AGENTS"/com.quantlab.desk-*.plist; do
      [ -f "$f" ] || continue
      found=1
      name="$(basename "$f" .plist)"
      name="${name#com.quantlab.desk-}"
      hour="$(grep -A1 '<key>Hour</key>' "$f" | grep -o '[0-9][0-9]*' | tail -1)"
      minute="$(grep -A1 '<key>Minute</key>' "$f" | grep -o '[0-9][0-9]*' | tail -1)"
      state="not loaded"
      launchctl print "$DOMAIN/$(label "$name")" > /dev/null 2>&1 && state="loaded"
      printf '%-20s %02d:%02d  %s\n' "$name" "$hour" "$minute" "$state"
    done
    [ "$found" = 1 ] || echo "no routines installed"
    ;;
  status)
    [ $# -eq 2 ] || usage; check_name "$2"; installed "$2"
    launchctl print "$DOMAIN/$(label "$2")" 2> /dev/null | grep -E 'state =|last exit code|runs =' ||
      echo "installed but not loaded: scripts/routine.sh install $2"
    log="$(ls -1t "$QHOME"/logs/desk-"$2"-*.log 2> /dev/null | head -1)"
    [ -n "$log" ] && { echo "latest log: $log"; tail -5 "$log"; }
    exit 0
    ;;
  run)
    [ $# -eq 2 ] || usage; check_name "$2"; installed "$2"
    launchctl kickstart "$DOMAIN/$(label "$2")"
    echo "started routine '$2' (it does nothing if today is already done)"
    ;;
  *) usage ;;
esac
