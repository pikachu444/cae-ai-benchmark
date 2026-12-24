#!/bin/bash
# Started by cron every 30 minutes. Turn off: touch out/export/STOP, or remove the cae-results-export crontab line.
umask 077
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$(dirname "$0")/../.." || exit 1
[ -e out/export/STOP ] && exit 0
exec 9>out/export/lock
flock -n 9 || exit 0
timeout 900 python3 -B tools/export/results_export.py >>out/export/export.log 2>&1
