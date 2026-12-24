#!/bin/bash
# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
# Install, remove and inspect scheduled research routines: launchd on macOS, systemd
# user timers on Linux. A routine runs scripts/desk_daily.sh with its own questions
# file; the whole process is in docs/routines.md.
#
#   scripts/routine.sh install NAME [--at HH:MM] [--refresh "fdata:binance_spot_1d fdata:yahoo_index_daily"]
#   scripts/routine.sh remove NAME
#   scripts/routine.sh list
#   scripts/routine.sh status NAME
#   scripts/routine.sh run NAME          # start it now (it still runs once per day)
#
# The routine is started every hour (and, on macOS, at login; on Linux, at boot if a
# start was missed). desk_daily.sh does nothing before --at (default 07:00 local time)
# and nothing once the UTC day is done, so the work happens once a day, at --at or at
# the first start after it. Installing again replaces the routine.
#
# Environment (optional): QUANTLAB_HOME (default <repo>/.quantlab);
# QUANTLAB_ROUTINE_BACKEND (launchd or systemd; default from the operating system);
# QUANTLAB_LAUNCH_AGENTS (default ~/Library/LaunchAgents) and QUANTLAB_SYSTEMD_USER_DIR
# (default ~/.config/systemd/user), used by the tests.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
QHOME="${QUANTLAB_HOME:-$REPO/.quantlab}"
mkdir -p "$QHOME" 2> /dev/null
QHOME="$(cd "$QHOME" && pwd)"
case "${QUANTLAB_ROUTINE_BACKEND:-$(uname -s)}" in
  launchd | Darwin) BACKEND=launchd ;;
  systemd | Linux) BACKEND=systemd ;;
  *) echo "routine.sh: no scheduler support for this system" >&2; exit 2 ;;
esac
AGENTS="${QUANTLAB_LAUNCH_AGENTS:-$HOME/Library/LaunchAgents}"
UNITS="${QUANTLAB_SYSTEMD_USER_DIR:-$HOME/.config/systemd/user}"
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
questions_of() {
  if [ "$1" = daily ]; then echo "$QHOME/desk/questions.txt"; else echo "$QHOME/desk/questions-$1.txt"; fi
}

# ---------------------------------------------------------------------------- launchd
label() { echo "com.quantlab.desk-$1"; }
plist_of() { echo "$AGENTS/$(label "$1").plist"; }
xml() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }

launchd_install() { # name at refresh
  local name="$1" at="$2" refresh="$3" plist
  plist="$(plist_of "$name")"
  mkdir -p "$AGENTS"
  cat > "$plist" << EOF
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
  <key>WorkingDirectory</key>
  <string>$(xml "$REPO")</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>QUANTLAB_HOME</key>
    <string>$(xml "$QHOME")</string>
    <key>QUANTLAB_DESK_ROUTINE</key>
    <string>$name</string>
    <key>QUANTLAB_DESK_REFRESH</key>
    <string>$refresh</string>
    <key>QUANTLAB_DESK_NOT_BEFORE</key>
    <string>$at</string>
  </dict>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>$((10#${at%%:*}))</integer>
    <key>Minute</key>
    <integer>$((10#${at##*:}))</integer>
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
  launchctl bootstrap "$DOMAIN" "$plist" || { echo "routine.sh: launchctl could not load $plist" >&2; exit 1; }
}
launchd_installed() { [ -f "$(plist_of "$1")" ]; }
launchd_remove() { launchctl bootout "$DOMAIN/$(label "$1")" 2> /dev/null; rm -f "$(plist_of "$1")"; }
launchd_names() {
  for f in "$AGENTS"/com.quantlab.desk-*.plist; do
    [ -f "$f" ] && { f="$(basename "$f" .plist)"; echo "${f#com.quantlab.desk-}"; }
  done
}
launchd_time() {
  local f h m
  f="$(plist_of "$1")"
  h="$(grep -A1 '<key>Hour</key>' "$f" | grep -o '[0-9][0-9]*' | tail -1)"
  m="$(grep -A1 '<key>Minute</key>' "$f" | grep -o '[0-9][0-9]*' | tail -1)"
  printf '%02d:%02d' "$h" "$m"
}
launchd_state() { launchctl print "$DOMAIN/$(label "$1")" > /dev/null 2>&1 && echo loaded || echo "not loaded"; }
launchd_status() {
  launchctl print "$DOMAIN/$(label "$1")" 2> /dev/null | grep -E 'state =|last exit code|runs =' ||
    echo "installed but not loaded: scripts/routine.sh install $1"
}
launchd_run() { launchctl kickstart "$DOMAIN/$(label "$1")"; }

# ---------------------------------------------------------------------------- systemd
unit() { echo "quantlab-desk-$1"; }

systemd_install() { # name at refresh
  local name="$1" at="$2" refresh="$3" u
  # systemd reads % as a specifier and quotes and backslashes in Environment= lines.
  case "$QHOME$REPO" in *[%\"\\]*) die "paths containing %, \" or \\ are not supported by systemd units" ;; esac
  u="$(unit "$name")"
  mkdir -p "$UNITS"
  cat > "$UNITS/$u.service" << EOF
# Written by scripts/routine.sh (quantlab research routine '$name'); see docs/routines.md.
[Unit]
Description=quantlab research routine $name

[Service]
Type=oneshot
Environment="QUANTLAB_HOME=$QHOME"
Environment="QUANTLAB_DESK_ROUTINE=$name"
Environment="QUANTLAB_DESK_REFRESH=$refresh"
Environment="QUANTLAB_DESK_NOT_BEFORE=$at"
# In the repository: quantlab reads .env (models, FD_DATA_ROOT) from the working folder.
WorkingDirectory=$REPO
ExecStart="$REPO/scripts/desk_daily.sh"
EOF
  cat > "$UNITS/$u.timer" << EOF
# Written by scripts/routine.sh (quantlab research routine '$name'); see docs/routines.md.
# Hourly at :${at##*:}; desk_daily.sh does nothing before $at or once the day is done.
[Unit]
Description=quantlab research routine $name, daily from $at

[Timer]
OnCalendar=*-*-* *:${at##*:}:00
Persistent=true

[Install]
WantedBy=timers.target
EOF
  systemctl --user daemon-reload &&
    systemctl --user enable --now "$u.timer" ||
    { echo "routine.sh: systemctl could not enable $u.timer" >&2; exit 1; }
}
systemd_installed() { [ -f "$UNITS/$(unit "$1").timer" ]; }
systemd_remove() {
  systemctl --user disable --now "$(unit "$1").timer" 2> /dev/null
  rm -f "$UNITS/$(unit "$1").timer" "$UNITS/$(unit "$1").service"
  systemctl --user daemon-reload
}
systemd_names() {
  for f in "$UNITS"/quantlab-desk-*.timer; do
    [ -f "$f" ] && { f="$(basename "$f" .timer)"; echo "${f#quantlab-desk-}"; }
  done
}
systemd_time() { grep -o 'QUANTLAB_DESK_NOT_BEFORE=[0-9:]*' "$UNITS/$(unit "$1").service" | cut -d= -f2; }
systemd_state() { systemctl --user is-active "$(unit "$1").timer" 2> /dev/null || true; }
systemd_status() {
  systemctl --user status --no-pager "$(unit "$1").timer" 2> /dev/null | head -5
  systemctl --user status --no-pager "$(unit "$1").service" 2> /dev/null | head -8
}
systemd_run() { systemctl --user start --no-block "$(unit "$1").service"; }

# ---------------------------------------------------------------------------- commands
install() {
  local name="$1" at="07:00" refresh="fdata:binance_spot_1d"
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
    die "--refresh takes sources such as 'fdata:binance_spot_1d excess:nasdaq_excess_daily'"
  mkdir -p "$QHOME/logs"
  "${BACKEND}_install" "$name" "$at" "$refresh"
  echo "installed routine '$name' ($BACKEND): daily from $at local time, retried hourly until the day is done"
  echo "  refreshes: $refresh"
  echo "  questions: $(questions_of "$name")"
  [ -f "$(questions_of "$name")" ] ||
    echo "  warning: no questions file yet; create it (ask each question by hand once first)"
  echo "  logs:      $QHOME/logs/desk-$name-YYYYMMDD.log"
}

need_installed() { "${BACKEND}_installed" "$1" || { echo "routine '$1' is not installed"; exit 1; }; }

case "${1:-}" in
  install) [ $# -ge 2 ] || usage; check_name "$2"; install "${@:2}" ;;
  remove)
    [ $# -eq 2 ] || usage; check_name "$2"; need_installed "$2"
    "${BACKEND}_remove" "$2"
    echo "removed routine '$2' (its questions, logs and answers are kept)"
    ;;
  list)
    [ $# -eq 1 ] || usage
    names="$("${BACKEND}_names")"
    [ -n "$names" ] || { echo "no routines installed"; exit 0; }
    for name in $names; do
      printf '%-20s %s  %s\n' "$name" "$("${BACKEND}_time" "$name")" "$("${BACKEND}_state" "$name")"
    done
    ;;
  status)
    [ $# -eq 2 ] || usage; check_name "$2"; need_installed "$2"
    "${BACKEND}_status" "$2"
    log="$(ls -1t "$QHOME"/logs/desk-"$2"-*.log 2> /dev/null | head -1)"
    [ -n "$log" ] && { echo "latest log: $log"; tail -5 "$log"; }
    exit 0
    ;;
  run)
    [ $# -eq 2 ] || usage; check_name "$2"; need_installed "$2"
    "${BACKEND}_run" "$2"
    echo "started routine '$2' (it does nothing before its time or if today is already done)"
    ;;
  *) usage ;;
esac
