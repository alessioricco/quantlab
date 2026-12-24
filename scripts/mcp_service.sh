#!/bin/bash
# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
# The quantlab MCP server as a systemd user service on a Linux server (docs/routines.md,
# "Running on a server"). It listens on 127.0.0.1 only, with a bearer token; clients on
# other machines reach it through an SSH tunnel.
#
#   scripts/mcp_service.sh install [--port 8765]
#   scripts/mcp_service.sh status
#   scripts/mcp_service.sh token      # print the token, to configure a client
#   scripts/mcp_service.sh remove     # the token file is kept
#
# The token is generated once into $QUANTLAB_HOME/mcp.env (readable only by you) and
# kept across reinstalls. Environment (optional): QUANTLAB_HOME (default
# <repo>/.quantlab), QUANTLAB_SYSTEMD_USER_DIR (default ~/.config/systemd/user).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
QHOME="${QUANTLAB_HOME:-$REPO/.quantlab}"
UNITS="${QUANTLAB_SYSTEMD_USER_DIR:-$HOME/.config/systemd/user}"
UNIT=quantlab-mcp.service
usage() {
  sed -n '8,11p' "$0" | sed 's/^# *//' >&2
  exit 2
}
die() {
  echo "mcp_service.sh: $*" >&2
  exit 2
}

case "${1:-}" in
  install)
    port=8765
    shift
    while [ $# -gt 0 ]; do
      case "$1" in
        --port) [ $# -ge 2 ] || usage; port="$2"; shift 2 ;;
        *) die "unknown option '$1'" ;;
      esac
    done
    printf '%s' "$port" | grep -Eq '^[0-9]{4,5}$' && [ "$port" -ge 1024 ] && [ "$port" -le 65535 ] ||
      die "--port needs a number from 1024 to 65535"
    mkdir -p "$QHOME"
    QHOME="$(cd "$QHOME" && pwd)"
    # systemd reads % as a specifier, and EnvironmentFile= takes an unquoted path.
    case "$QHOME$REPO" in *[%\"\\\ ]*) die "paths containing spaces, %, \" or \\ are not supported by systemd units" ;; esac
    # Our own server (on a reinstall) must not count as "another program".
    systemctl --user stop "$UNIT" 2> /dev/null
    if command -v ss > /dev/null && ss -ltn "( sport = :$port )" | grep -q LISTEN; then
      die "port $port is in use by another program; choose another with --port"
    fi
    env_file="$QHOME/mcp.env"
    if [ ! -f "$env_file" ]; then
      (umask 077 && printf 'QUANTLAB_MCP_HTTP_TOKEN=%s\n' \
        "$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')" > "$env_file")
    fi
    chmod 600 "$env_file"
    mkdir -p "$UNITS"
    cat > "$UNITS/$UNIT" << UNIT_EOF
# Written by scripts/mcp_service.sh; see docs/routines.md.
[Unit]
Description=quantlab MCP server (127.0.0.1:$port)

[Service]
EnvironmentFile=$env_file
Environment="QUANTLAB_HOME=$QHOME"
# In the repository: quantlab reads .env (models, FD_DATA_ROOT) from the working folder.
WorkingDirectory=$REPO
ExecStart="$REPO/.venv/bin/quantlab" mcp --http --port $port
Restart=on-failure

[Install]
WantedBy=default.target
UNIT_EOF
    systemctl --user daemon-reload && systemctl --user enable --now "$UNIT" ||
      { echo "mcp_service.sh: systemctl could not start $UNIT" >&2; exit 1; }
    # "active" is not enough: systemd restarts a failing server, which looks active in
    # between. Wait until the port is actually listening.
    up=0
    for _ in $(seq 0 "${QUANTLAB_MCP_START_WAIT:-20}"); do
      if ss -ltn "( sport = :$port )" | grep -q LISTEN; then up=1; break; fi
      [ "${QUANTLAB_MCP_START_WAIT:-20}" = 0 ] || sleep 1
    done
    [ "$up" = 1 ] || {
      echo "mcp_service.sh: the server is not listening on 127.0.0.1:$port; see: journalctl --user -u $UNIT" >&2
      exit 1
    }
    echo "the MCP server runs on 127.0.0.1:$port of this machine, path /mcp"
    echo "  token: scripts/mcp_service.sh token (kept in $env_file)"
    ;;
  status) [ $# -eq 1 ] || usage; systemctl --user status --no-pager "$UNIT" | head -12 ;;
  token)
    [ $# -eq 1 ] || usage
    [ -f "$QHOME/mcp.env" ] || { echo "no token yet: scripts/mcp_service.sh install" >&2; exit 1; }
    grep '^QUANTLAB_MCP_HTTP_TOKEN=' "$QHOME/mcp.env" | cut -d= -f2-
    ;;
  remove)
    [ $# -eq 1 ] || usage
    systemctl --user disable --now "$UNIT" 2> /dev/null
    rm -f "$UNITS/$UNIT"
    systemctl --user daemon-reload
    echo "removed the MCP service (the token file is kept)"
    ;;
  *) usage ;;
esac
