#!/bin/bash
# Follow the 62 joint runs: fetch the first 20, check them, then run the other 42 one batch after another on each machine.
# Runs in tmux. Stop before the next batch: touch batches/stress62.STOP
#   CAE_KAG42 KAGGLE_USER CAE_JOBS CAE_LAPTOP CAE_LAPTOP_PY as in the other scripts; CAE_REVIEW = parent folder of the laptop batches
B=$CAE_KAG42/batches; HERE=$(cd "$(dirname "$0")" && pwd); SSH="ssh -oBatchMode=yes -oConnectTimeout=20 $CAE_LAPTOP"
exec 9>$B/stress62.lock; flock -n 9 || { echo already running; exit 1; }
say() { echo "$(date '+%F %T') $*"; }
halt() { [ -e $B/stress62.STOP ]; }
get() { python3 -c "import json,sys;v=json.loads(sys.argv[1] or '{}').get(sys.argv[2]);print('' if v is None else v)" "$1" "$2" 2>/dev/null; }
left() { kaggle quota 2>/dev/null | awk '$1=="GPU"{sub("h","",$3);print $3}'; }
kag() { # NAME HOURS: start unless started, wait, fetch
  b=$B/$1; [ -e $b/fetched ] && return 0
  while [ ! -e $b/submitted ]; do
    halt && return 1; q=$(left); [ -n "$q" ] || { sleep 300; continue; }
    python3 -c "import sys;sys.exit(not float('$q')>=$2+.3)" || { say "REVIEW $1 needs $2 h, Kaggle has $q h left"; return 1; }
    r=$(kaggle kernels push -p $b/kernel --accelerator NvidiaTeslaT4 2>&1 | grep -v outdated); say "$1 $r"
    if echo "$r" | grep -q 'successfully pushed'; then date -Is > $b/submitted
    elif echo "$r" | grep -qiE 'Maximum batch GPU session|429|timed out|connection|50[0-9]'; then sleep 900; else say "REVIEW $1 refused"; return 1; fi
  done
  until s=$(kaggle kernels status $KAGGLE_USER/$1 2>&1 | grep -oE 'WorkerStatus\.(COMPLETE|ERROR|CANCEL_ACKNOWLEDGED)'); do sleep 300; done
  say "$1 $s"; mkdir -p $b/received; for i in 1 2 3; do kaggle kernels output $KAGGLE_USER/$1 -p $b/received >/dev/null 2>&1 && break; sleep 120; done
  say "$1 fetched $(ls $b/received/*/result.json 2>/dev/null | wc -l)"; [ "$s" = WorkerStatus.COMPLETE ] && touch $b/fetched
  [ "$s" = WorkerStatus.CANCEL_ACKNOWLEDGED ] && touch $b/cancelled
}
lap() { # NAME FOLDER TASK
  b=$B/$1; [ -e $b/fetched ] && return 0; n=0
  while :; do
    s=$($SSH "$CAE_LAPTOP_PY -X utf8 -B $CAE_REVIEW\\$2\\lap_stress42.py state" 2>/dev/null | sed -n 's/^STRESSLAP //p')
    [ -n "$(get "$s" done)" ] && break
    if [ "$(get "$s" active)" = False ]; then
      halt && return 1; [ $n -ge 12 ] && { say "REVIEW $1 started $n times"; return 1; }
      n=$((n+1)); $SSH "schtasks /Run /TN $3" >/dev/null 2>&1; say "$1 start $n, finished runs $(get "$s" runs)"
    fi
    sleep 300
  done
  mkdir -p $b/received; scp -qr $CAE_LAPTOP:$(echo $CAE_REVIEW | tr '\\' /)/$2/out/. $b/received/ && touch $b/fetched; say "$1 fetched $(ls $b/received/*/result.json | wc -l), $s"
}
# The 13 Kaggle runs of the first 20 go to the laptop (l0, same payload) only after Kaggle confirms that k1 is cancelled.
lap cae-stress62-l1 stress62 CAE-Stress62; FIRST=cae-stress62-k1; say "waiting for the end or the cancellation of k1"; kag $FIRST 8
if [ -e $B/$FIRST/cancelled ]; then
  ls $B/$FIRST/received/*/result.json >/dev/null 2>&1 && { say "REVIEW k1 was cancelled after some runs had finished"; exit 1; }
  FIRST=cae-stress62-l0; lap $FIRST stress62-l0 CAE-Stress62-l0
fi
[ -e $B/stress62.go ] || { python3 $HERE/check62.py $CAE_JOBS $B/$FIRST $B/cae-stress62-l1 > $B/stress62.first20 2>&1 && touch $B/stress62.go; cat $B/stress62.first20; }
[ -e $B/stress62.go ] && ! halt || { say "REVIEW the other 42 runs are not started"; exit 1; }
say "FIRST20 passed, starting the other 42"
( kag cae-stress62-k2 9.3 && kag cae-stress62-k3 8.3 && kag cae-stress62-k4 5.6; say "Kaggle lane ended" ) &
( lap cae-stress62-l2 stress62-l2 CAE-Stress62-l2 && lap cae-stress62-l3 stress62-l3 CAE-Stress62-l3; say "laptop lane ended" ) &
wait; python3 $HERE/check62.py $CAE_JOBS $B/$FIRST $B/cae-stress62-l[1-3] $B/cae-stress62-k[2-4]; say "ALL62 ended"
