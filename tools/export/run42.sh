#!/bin/bash
# Started by cron every 30 minutes. Turn off: touch out/export/STOP42, or remove the cae-long42-export crontab line.
umask 077
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$(dirname "$0")/../.." || exit 1
[ -e out/export/STOP42 ] && exit 0
exec 9>out/export/lock42
flock -n 9 || exit 0
source out/review37/env.sh
timeout 600 python3 -B tools/export/long42_export.py "$@" >>out/export/long42.log 2>&1
