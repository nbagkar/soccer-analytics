#!/usr/bin/env bash
# Refresh the data on a local schedule (macOS launchd), not only when the dashboard opens.
#
# Runs `soccer serve --once` at 07:15 and 19:15: results, fixtures, live scores, injury news,
# squads, and the API-Football xG backfill, the same jobs the dashboard's auto-refresh runs.
# A failing source (offline, Mac asleep) is logged in refresh_log and the run still exits 0;
# launchd runs a missed slot when the Mac wakes. Why it exists: with the dashboard unopened
# for 19 days, results froze on 2026-11-08 (PL 30 matches behind by 2026-12-07).
#
#   scripts/launchd_serve.sh install     write the agent and load it
#   scripts/launchd_serve.sh uninstall   unload and remove it
#   scripts/launchd_serve.sh status      is it loaded, and the log's tail
#   scripts/launchd_serve.sh run         one dated run (what the agent calls)
#
# Log: data/logs/serve.log. Each run is bracketed by a UTC-dated start line and an `exit=N`
# line, so a crash before the job writes anything (2026-12-21: the venv's x86_64 wheels
# stopped loading on an arm64 Mac) is dated and visible, not one bare traceback. $0: about 25 s of free downloads per run.
set -euo pipefail

LABEL="com.soccer-analytics.serve"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$REPO/data/logs/serve.log"
DOMAIN="gui/$(id -u)"

install() {
  [[ -x "$REPO/.venv/bin/soccer" ]] || { echo "No $REPO/.venv/bin/soccer: install first." >&2; exit 1; }
  mkdir -p "$REPO/data/logs" "$(dirname "$PLIST")"
  cat >"$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>$LABEL</string>
	<key>ProgramArguments</key>
	<array>
		<string>/bin/bash</string>
		<string>$REPO/scripts/launchd_serve.sh</string>
		<string>run</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>COLUMNS</key>
		<string>120</string>
	</dict>
	<key>WorkingDirectory</key>
	<string>$REPO</string>
	<key>StandardOutPath</key>
	<string>$LOG</string>
	<key>StandardErrorPath</key>
	<string>$LOG</string>
	<key>StartCalendarInterval</key>
	<array>
		<dict><key>Hour</key><integer>7</integer><key>Minute</key><integer>15</integer></dict>
		<dict><key>Hour</key><integer>19</integer><key>Minute</key><integer>15</integer></dict>
	</array>
</dict>
</plist>
EOF
  plutil -lint "$PLIST" >/dev/null
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  launchctl bootstrap "$DOMAIN" "$PLIST"
  echo "Installed $LABEL (07:15 and 19:15). Log: $LOG"
}

uninstall() {
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Removed $LABEL."
}

run() {
  cd "$REPO"
  echo "=== $(date -u '+%Y-%m-%dT%H:%M:%SZ') serve --once ($(uname -m)) ==="
  local code=0
  "$REPO/.venv/bin/soccer" serve --once || code=$?
  echo "=== $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$code ==="
  return "$code"
}

status() {
  launchctl print "$DOMAIN/$LABEL" 2>/dev/null | grep -E "state|last exit code|runs" || echo "$LABEL is not loaded."
  [[ -f "$LOG" ]] && tail -n 15 "$LOG"
}

case "${1:-}" in
  install) install ;;
  uninstall) uninstall ;;
  status) status ;;
  run) run ;;
  *) echo "usage: $0 install|uninstall|status|run" >&2; exit 2 ;;
esac
